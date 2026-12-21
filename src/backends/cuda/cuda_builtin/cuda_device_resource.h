[[nodiscard]] __device__ constexpr auto lc_infinity_half() noexcept { return __ushort_as_half(static_cast<unsigned short>(0x7c00u)); }
[[nodiscard]] __device__ constexpr auto lc_infinity_float() noexcept { return __int_as_float(0x7f800000u); }
[[nodiscard]] __device__ constexpr auto lc_infinity_double() noexcept { return __longlong_as_double(0x7ff0000000000000ull); }

#if LC_NVRTC_VERSION < 110200
#define LC_CONSTANT const
#else
#define LC_CONSTANT constexpr
#endif

#if LC_NVRTC_VERSION < 110200
__device__ void lc_assume(bool) noexcept {}
#else
#define lc_assume(...) __builtin_assume(__VA_ARGS__)
#endif

[[noreturn]] void lc_trap() noexcept { asm volatile("trap;"); }

void lc_debug_break() noexcept { /* currently do nothing */
}

template<typename T = void>
[[noreturn]] __device__ T lc_unreachable(
    const char *file, int line) noexcept {
#if LC_NVRTC_VERSION < 110300 || defined(LUISA_DEBUG)
    printf("Unreachable code reached [%s:%d]\n", file, line);
    lc_trap();
#else
    __builtin_unreachable();
#endif
}

template<typename T = void>
[[noreturn]] __device__ T lc_unreachable_with_message(
    const char *file, int line, const char *msg) noexcept {
#if LC_NVRTC_VERSION < 110300 || defined(LUISA_DEBUG)
    printf("Unreachable code reached [%s:%d]\nMessage: %s\n", file, line, msg);
    lc_trap();
#else
    __builtin_unreachable();
#endif
}

#define STRINGIFY2(x) #x
#define STRINGIFY(x) STRINGIFY2(x)

#ifdef LUISA_DEBUG

#define lc_assert(x)                                                                     \
    do {                                                                                 \
        if (!(x)) {                                                                      \
            printf("Assertion failed: " #x " [" __FILE__ ":" STRINGIFY(__LINE__) "]\n"); \
            lc_trap();                                                                   \
        }                                                                                \
    } while (false)

#define lc_assert_with_message(x, msg)                                                                     \
    do {                                                                                                   \
        if (!(x)) {                                                                                        \
            printf("Assertion failed: " #x " [" __FILE__ ":" STRINGIFY(__LINE__) "]\nMessage: %s\n", msg); \
            lc_trap();                                                                                     \
        }                                                                                                  \
    } while (false)

#define lc_check_in_bounds(size, max_size)                               \
    do {                                                                 \
        if (!((size) < (max_size))) {                                    \
            printf("Out of bounds: !(%s: %llu < %s: %llu) [%s:%d:%s]\n", \
                   #size, static_cast<size_t>(size),                     \
                   #max_size, static_cast<size_t>(max_size),             \
                   __FILE__, static_cast<int>(__LINE__),                 \
                   __FUNCTION__);                                        \
            lc_trap();                                                   \
        }                                                                \
    } while (false)

#else
__device__ void lc_assert(bool) noexcept {}
__device__ void lc_assert_with_message(bool, const char *) noexcept {}
#endif

template<typename T>
[[nodiscard]] __device__ auto lc_address_of(T &object) noexcept {
    return reinterpret_cast<lc_ulong>(&object);
}

[[nodiscard]] __device__ auto lc_bits_to_half(lc_ushort bits) noexcept {
    return *reinterpret_cast<const lc_half *>(&bits);
}

[[nodiscard]] __device__ auto lc_half_to_bits(lc_half h) noexcept {
    return *reinterpret_cast<const lc_ushort *>(&h);
}

template<size_t alignment, size_t size>
struct alignas(alignment) lc_aligned_storage {
    unsigned char data[size];
};

struct alignas(16) LCIndirectHeader {
    lc_uint size;
};

struct alignas(16) LCIndirectDispatch {
    lc_uint3 block_size;
    lc_uint4 dispatch_size_and_kernel_id;
};

struct alignas(16) LCIndirectBuffer {
    void *__restrict__ data;
    lc_uint offset;
    lc_uint capacity;

    [[nodiscard]] auto header() const noexcept {
        return reinterpret_cast<LCIndirectHeader *>(data);
    }

    [[nodiscard]] auto dispatches() const noexcept {
        return reinterpret_cast<LCIndirectDispatch *>(reinterpret_cast<lc_ulong>(data) + sizeof(LCIndirectHeader));
    }
};

void lc_indirect_set_dispatch_count(const LCIndirectBuffer buffer, lc_uint count) noexcept {
#ifdef LUISA_DEBUG
    lc_check_in_bounds(buffer.offset + count, buffer.capacity + 1u);
#endif
    buffer.header()->size = count;
}

void lc_indirect_set_dispatch_kernel(const LCIndirectBuffer buffer, lc_uint index, lc_uint3 block_size, lc_uint3 dispatch_size, lc_uint kernel_id) noexcept {
#ifdef LUISA_DEBUG
    lc_check_in_bounds(index, buffer.header()->size);
    lc_check_in_bounds(index + buffer.offset, buffer.capacity);
#endif
    buffer.dispatches()[index + buffer.offset] = LCIndirectDispatch{block_size, lc_make_uint4(dispatch_size, kernel_id)};
}

template<typename T>
struct LCBuffer {
    T *__restrict__ ptr;
    size_t size_bytes;
};

template<typename T>
struct LCBuffer<const T> {
    const T *__restrict__ ptr;
    size_t size_bytes;
    LCBuffer(LCBuffer<T> buffer) noexcept
        : ptr{buffer.ptr}, size_bytes{buffer.size_bytes} {}
    LCBuffer() noexcept = default;
};

template<typename T>
[[nodiscard]] __device__ auto lc_buffer_size(LCBuffer<T> buffer) noexcept {
    return buffer.size_bytes / sizeof(T);
}

template<typename T, typename Index>
[[nodiscard]] __device__ T lc_buffer_read(LCBuffer<T> buffer, Index index) noexcept {
    lc_assume(__isGlobal(buffer.ptr));
#ifdef LUISA_DEBUG
    lc_check_in_bounds(index, lc_buffer_size(buffer));
#endif
    return buffer.ptr[index];
}

template<typename T, typename Index>
[[nodiscard]] __device__ T lc_buffer_volatile_read(LCBuffer<T> buffer, Index index) noexcept {
    lc_assume(__isGlobal(buffer.ptr));
#ifdef LUISA_DEBUG
    lc_check_in_bounds(index, lc_buffer_size(buffer));
#endif
    __threadfence();
    return buffer.ptr[index];
}

template<typename T, typename Index>
__device__ void lc_buffer_write(LCBuffer<T> buffer, Index index, T value) noexcept {
    lc_assume(__isGlobal(buffer.ptr));
#ifdef LUISA_DEBUG
    lc_check_in_bounds(index, lc_buffer_size(buffer));
#endif
    buffer.ptr[index] = value;
}

template<typename T, typename Index>
__device__ void lc_buffer_volatile_write(LCBuffer<T> buffer, Index index, T value) noexcept {
    lc_assume(__isGlobal(buffer.ptr));
#ifdef LUISA_DEBUG
    lc_check_in_bounds(index, lc_buffer_size(buffer));
#endif
    buffer.ptr[index] = value;
    __threadfence();
}

template<typename T>
[[nodiscard]] __device__ auto lc_buffer_address(LCBuffer<T> buffer) noexcept {
    lc_assume(__isGlobal(buffer.ptr));
    return reinterpret_cast<lc_ulong>(buffer.ptr);
}

enum struct LCPixelStorage {

    BYTE1,
    BYTE2,
    BYTE4,

    SHORT1,
    SHORT2,
    SHORT4,

    INT1,
    INT2,
    INT4,

    HALF1,
    HALF2,
    HALF4,

    FLOAT1,
    FLOAT2,
    FLOAT4
};

struct alignas(16) LCSurface {
    unsigned long long handle;
    unsigned long long storage;      // packed: [0:15]=w, [16:31]=h, [32:47]=d, [48:55]=pixel_storage, [56:63]=base_level
    unsigned long long sampler_table;
    unsigned long long single_tex;
    [[nodiscard]] __device__ auto pixel_storage() const noexcept {
        return static_cast<LCPixelStorage>((storage >> 48u) & 0xFFu);
    }
    [[nodiscard]] __device__ auto base_level() const noexcept {
        return static_cast<lc_uint>((storage >> 56u) & 0xFFu);
    }
};

static_assert(sizeof(LCSurface) == 32);

template<typename A, typename B>
struct lc_is_same {
    [[nodiscard]] static constexpr auto value() noexcept { return false; };
};

template<typename A>
struct lc_is_same<A, A> {
    [[nodiscard]] static constexpr auto value() noexcept { return true; };
};

template<typename...>
struct lc_always_false {
    [[nodiscard]] static constexpr auto value() noexcept { return false; };
};

template<typename P>
[[nodiscard]] __device__ auto lc_texel_to_float(P x) noexcept {
    if constexpr (lc_is_same<P, char>::value()) {
        return static_cast<unsigned char>(x) * (1.0f / 255.0f);
    } else if constexpr (lc_is_same<P, short>::value()) {
        return static_cast<unsigned short>(x) * (1.0f / 65535.0f);
    } else if constexpr (lc_is_same<P, lc_half>::value()) {
        return static_cast<float>(x);
    } else if constexpr (lc_is_same<P, lc_float>::value()) {
        return x;
    }
    return 0.0f;
}

template<typename P>
[[nodiscard]] __device__ auto lc_texel_to_int(P x) noexcept {
    if constexpr (lc_is_same<P, char>::value()) {
        return static_cast<lc_int>(x);
    } else if constexpr (lc_is_same<P, short>::value()) {
        return static_cast<lc_int>(x);
    } else if constexpr (lc_is_same<P, lc_int>::value()) {
        return x;
    }
    return 0;
}

template<typename P>
[[nodiscard]] __device__ auto lc_texel_to_uint(P x) noexcept {
    if constexpr (lc_is_same<P, char>::value()) {
        return static_cast<lc_uint>(static_cast<unsigned char>(x));
    } else if constexpr (lc_is_same<P, short>::value()) {
        return static_cast<lc_uint>(static_cast<unsigned short>(x));
    } else if constexpr (lc_is_same<P, lc_int>::value()) {
        return static_cast<lc_uint>(x);
    }
    return 0u;
}

template<typename T, typename P>
[[nodiscard]] __device__ auto lc_texel_read_convert(P p) noexcept {
    if constexpr (lc_is_same<T, lc_float>::value()) {
        return lc_texel_to_float<P>(p);
    } else if constexpr (lc_is_same<T, lc_int>::value()) {
        return lc_texel_to_int<P>(p);
    } else if constexpr (lc_is_same<T, lc_uint>::value()) {
        return lc_texel_to_uint<P>(p);
    } else {
        static_assert(lc_always_false<T, P>::value());
    }
}

template<typename P>
[[nodiscard]] __device__ auto lc_float_to_texel(lc_float x) noexcept {
    if constexpr (lc_is_same<P, char>::value()) {
        return static_cast<char>(static_cast<unsigned char>(lc_round(lc_saturate(x) * 255.0f)));
    } else if constexpr (lc_is_same<P, short>::value()) {
        return static_cast<short>(static_cast<unsigned short>(lc_round(lc_saturate(x) * 65535.0f)));
    } else if constexpr (lc_is_same<P, lc_half>::value()) {
        return static_cast<lc_half>(x);
    } else if constexpr (lc_is_same<P, lc_float>::value()) {
        return x;
    }
    return P{};
}

template<typename P>
[[nodiscard]] __device__ auto lc_int_to_texel(lc_int x) noexcept {
    if constexpr (lc_is_same<P, char>::value()) {
        return static_cast<char>(x);
    } else if constexpr (lc_is_same<P, short>::value()) {
        return static_cast<short>(x);
    } else if constexpr (lc_is_same<P, lc_int>::value()) {
        return x;
    }
    return P{};
}

template<typename P>
[[nodiscard]] __device__ auto lc_uint_to_texel(lc_uint x) noexcept {
    if constexpr (lc_is_same<P, char>::value()) {
        return static_cast<char>(static_cast<unsigned char>(x));
    } else if constexpr (lc_is_same<P, short>::value()) {
        return static_cast<short>(static_cast<unsigned short>(x));
    } else if constexpr (lc_is_same<P, lc_int>::value()) {
        return static_cast<lc_int>(x);
    }
    return P{};
}

template<typename P, typename T>
[[nodiscard]] __device__ auto lc_texel_write_convert(T t) noexcept {
    if constexpr (lc_is_same<T, lc_float>::value()) {
        return lc_float_to_texel<P>(t);
    } else if constexpr (lc_is_same<T, lc_int>::value()) {
        return lc_int_to_texel<P>(t);
    } else if constexpr (lc_is_same<T, lc_uint>::value()) {
        return lc_uint_to_texel<P>(t);
    } else {
        static_assert(lc_always_false<T, P>::value());
    }
}

template<typename T>
struct lc_vec4 {};

template<>
struct lc_vec4<lc_int> {
    using type = lc_int4;
};

template<>
struct lc_vec4<lc_uint> {
    using type = lc_uint4;
};

template<>
struct lc_vec4<lc_float> {
    using type = lc_float4;
};

template<typename T>
using lc_vec4_t = typename lc_vec4<T>::type;

template<typename T>
[[nodiscard]] __device__ auto lc_surf2d_read(LCSurface surf, lc_uint2 p) noexcept {
    lc_vec4_t<T> result{0, 0, 0, 0};
    switch (surf.pixel_storage()) {
        case LCPixelStorage::BYTE1: {
            int x;
            asm("suld.b.2d.b8.zero %0, [%1, {%2, %3}];"
                : "=r"(x)
                : "l"(surf.handle), "r"(p.x * (int)sizeof(char)), "r"(p.y)
                : "memory");
            result.x = lc_texel_read_convert<T, char>(x);
            break;
        }
        case LCPixelStorage::BYTE2: {
            int x, y;
            asm("suld.b.2d.v2.b8.zero {%0, %1}, [%2, {%3, %4}];"
                : "=r"(x), "=r"(y)
                : "l"(surf.handle), "r"(p.x * (int)sizeof(char2)), "r"(p.y)
                : "memory");
            result.x = lc_texel_read_convert<T, char>(x);
            result.y = lc_texel_read_convert<T, char>(y);
            break;
        }
        case LCPixelStorage::BYTE4: {
            int x, y, z, w;
            asm("suld.b.2d.v4.b8.zero {%0, %1, %2, %3}, [%4, {%5, %6}];"
                : "=r"(x), "=r"(y), "=r"(z), "=r"(w)
                : "l"(surf.handle), "r"(p.x * (int)sizeof(char4)), "r"(p.y)
                : "memory");
            result.x = lc_texel_read_convert<T, char>(x);
            result.y = lc_texel_read_convert<T, char>(y);
            result.z = lc_texel_read_convert<T, char>(z);
            result.w = lc_texel_read_convert<T, char>(w);
            break;
        }
        case LCPixelStorage::SHORT1: {
            int x;
            asm("suld.b.2d.b16.zero %0, [%1, {%2, %3}];"
                : "=r"(x)
                : "l"(surf.handle), "r"(p.x * (int)sizeof(short)), "r"(p.y)
                : "memory");
            result.x = lc_texel_read_convert<T, short>(x);
            break;
        }
        case LCPixelStorage::SHORT2: {
            int x, y;
            asm("suld.b.2d.v2.b16.zero {%0, %1}, [%2, {%3, %4}];"
                : "=r"(x), "=r"(y)
                : "l"(surf.handle), "r"(p.x * (int)sizeof(short2)), "r"(p.y)
                : "memory");
            result.x = lc_texel_read_convert<T, short>(x);
            result.y = lc_texel_read_convert<T, short>(y);
            break;
        }
        case LCPixelStorage::SHORT4: {
            int x, y, z, w;
            asm("suld.b.2d.v4.b16.zero {%0, %1, %2, %3}, [%4, {%5, %6}];"
                : "=r"(x), "=r"(y), "=r"(z), "=r"(w)
                : "l"(surf.handle), "r"(p.x * (int)sizeof(short4)), "r"(p.y)
                : "memory");
            result.x = lc_texel_read_convert<T, short>(x);
            result.y = lc_texel_read_convert<T, short>(y);
            result.z = lc_texel_read_convert<T, short>(z);
            result.w = lc_texel_read_convert<T, short>(w);
            break;
        }
        case LCPixelStorage::INT1: {
            int x;
            asm("suld.b.2d.b32.zero %0, [%1, {%2, %3}];"
                : "=r"(x)
                : "l"(surf.handle), "r"(p.x * (int)sizeof(int)), "r"(p.y)
                : "memory");
            result.x = lc_texel_read_convert<T, int>(x);
            break;
        }
        case LCPixelStorage::INT2: {
            int x, y;
            asm("suld.b.2d.v2.b32.zero {%0, %1}, [%2, {%3, %4}];"
                : "=r"(x), "=r"(y)
                : "l"(surf.handle), "r"(p.x * (int)sizeof(int2)), "r"(p.y)
                : "memory");
            result.x = lc_texel_read_convert<T, int>(x);
            result.y = lc_texel_read_convert<T, int>(y);
            break;
        }
        case LCPixelStorage::INT4: {
            int x, y, z, w;
            asm("suld.b.2d.v4.b32.zero {%0, %1, %2, %3}, [%4, {%5, %6}];"
                : "=r"(x), "=r"(y), "=r"(z), "=r"(w)
                : "l"(surf.handle), "r"(p.x * (int)sizeof(int4)), "r"(p.y)
                : "memory");
            result.x = lc_texel_read_convert<T, int>(x);
            result.y = lc_texel_read_convert<T, int>(y);
            result.z = lc_texel_read_convert<T, int>(z);
            result.w = lc_texel_read_convert<T, int>(w);
            break;
        }
        case LCPixelStorage::HALF1: {
            lc_uint x;
            asm("suld.b.2d.b16.zero %0, [%1, {%2, %3}];"
                : "=r"(x)
                : "l"(surf.handle), "r"(p.x * (int)sizeof(lc_half)), "r"(p.y)
                : "memory");
            result.x = lc_texel_read_convert<T, lc_half>(lc_bits_to_half(static_cast<lc_ushort>(x)));
            break;
        }
        case LCPixelStorage::HALF2: {
            lc_uint x, y;
            asm("suld.b.2d.v2.b16.zero {%0, %1}, [%2, {%3, %4}];"
                : "=r"(x), "=r"(y)
                : "l"(surf.handle), "r"(p.x * (int)sizeof(lc_half2)), "r"(p.y)
                : "memory");
            result.x = lc_texel_read_convert<T, lc_half>(lc_bits_to_half(static_cast<lc_ushort>(x)));
            result.y = lc_texel_read_convert<T, lc_half>(lc_bits_to_half(static_cast<lc_ushort>(y)));
            break;
        }
        case LCPixelStorage::HALF4: {
            lc_uint x, y, z, w;
            asm("suld.b.2d.v4.b16.zero {%0, %1, %2, %3}, [%4, {%5, %6}];"
                : "=r"(x), "=r"(y), "=r"(z), "=r"(w)
                : "l"(surf.handle), "r"(p.x * (int)sizeof(lc_half4)), "r"(p.y)
                : "memory");
            result.x = lc_texel_read_convert<T, lc_half>(lc_bits_to_half(static_cast<lc_ushort>(x)));
            result.y = lc_texel_read_convert<T, lc_half>(lc_bits_to_half(static_cast<lc_ushort>(y)));
            result.z = lc_texel_read_convert<T, lc_half>(lc_bits_to_half(static_cast<lc_ushort>(z)));
            result.w = lc_texel_read_convert<T, lc_half>(lc_bits_to_half(static_cast<lc_ushort>(w)));
            break;
        }
        case LCPixelStorage::FLOAT1: {
            float x;
            asm("suld.b.2d.b32.zero %0, [%1, {%2, %3}];"
                : "=f"(x)
                : "l"(surf.handle), "r"(p.x * (int)sizeof(float)), "r"(p.y)
                : "memory");
            result.x = lc_texel_read_convert<T, float>(x);
            break;
        }
        case LCPixelStorage::FLOAT2: {
            float x, y;
            asm("suld.b.2d.v2.b32.zero {%0, %1}, [%2, {%3, %4}];"
                : "=f"(x), "=f"(y)
                : "l"(surf.handle), "r"(p.x * (int)sizeof(float2)), "r"(p.y)
                : "memory");
            result.x = lc_texel_read_convert<T, float>(x);
            result.y = lc_texel_read_convert<T, float>(y);
            break;
        }
        case LCPixelStorage::FLOAT4: {
            float x, y, z, w;
            asm("suld.b.2d.v4.b32.zero {%0, %1, %2, %3}, [%4, {%5, %6}];"
                : "=f"(x), "=f"(y), "=f"(z), "=f"(w)
                : "l"(surf.handle), "r"(p.x * (int)sizeof(float4)), "r"(p.y)
                : "memory");
            result.x = lc_texel_read_convert<T, float>(x);
            result.y = lc_texel_read_convert<T, float>(y);
            result.z = lc_texel_read_convert<T, float>(z);
            result.w = lc_texel_read_convert<T, float>(w);
            break;
        }
        default: __builtin_unreachable();
    }
    return result;
}

template<typename T, typename V>
__device__ void lc_surf2d_write(LCSurface surf, lc_uint2 p, V value) noexcept {
    switch (surf.pixel_storage()) {
        case LCPixelStorage::BYTE1: {
            int v = lc_texel_write_convert<char>(value.x);
            asm volatile("sust.b.2d.b8.zero [%0, {%1, %2}], %3;"
                         :
                         : "l"(surf.handle), "r"(p.x * (int)(sizeof(char))), "r"(p.y), "r"(v)
                         : "memory");
            break;
        }
        case LCPixelStorage::BYTE2: {
            int vx = lc_texel_write_convert<char>(value.x);
            int vy = lc_texel_write_convert<char>(value.y);
            asm volatile("sust.b.2d.v2.b8.zero [%0, {%1, %2}], {%3, %4};"
                         :
                         : "l"(surf.handle), "r"(p.x * (int)(sizeof(char2))), "r"(p.y), "r"(vx), "r"(vy)
                         : "memory");
            break;
        }
        case LCPixelStorage::BYTE4: {
            int vx = lc_texel_write_convert<char>(value.x);
            int vy = lc_texel_write_convert<char>(value.y);
            int vz = lc_texel_write_convert<char>(value.z);
            int vw = lc_texel_write_convert<char>(value.w);
            asm volatile("sust.b.2d.v4.b8.zero [%0, {%1, %2}], {%3, %4, %5, %6};"
                         :
                         : "l"(surf.handle), "r"(p.x * (int)(sizeof(char4))), "r"(p.y), "r"(vx), "r"(vy), "r"(vz), "r"(vw)
                         : "memory");
            break;
        }
        case LCPixelStorage::SHORT1: {
            int v = lc_texel_write_convert<short>(value.x);
            asm volatile("sust.b.2d.b16.zero [%0, {%1, %2}], %3;"
                         :
                         : "l"(surf.handle), "r"(p.x * (int)(sizeof(short))), "r"(p.y), "r"(v)
                         : "memory");
            break;
        }
        case LCPixelStorage::SHORT2: {
            int vx = lc_texel_write_convert<short>(value.x);
            int vy = lc_texel_write_convert<short>(value.y);
            asm volatile("sust.b.2d.v2.b16.zero [%0, {%1, %2}], {%3, %4};"
                         :
                         : "l"(surf.handle), "r"(p.x * (int)(sizeof(short2))), "r"(p.y), "r"(vx), "r"(vy)
                         : "memory");
            break;
        }
        case LCPixelStorage::SHORT4: {
            int vx = lc_texel_write_convert<short>(value.x);
            int vy = lc_texel_write_convert<short>(value.y);
            int vz = lc_texel_write_convert<short>(value.z);
            int vw = lc_texel_write_convert<short>(value.w);
            asm volatile("sust.b.2d.v4.b16.zero [%0, {%1, %2}], {%3, %4, %5, %6};"
                         :
                         : "l"(surf.handle), "r"(p.x * (int)(sizeof(short4))), "r"(p.y), "r"(vx), "r"(vy), "r"(vz), "r"(vw)
                         : "memory");
            break;
        }
        case LCPixelStorage::INT1: {
            int v = lc_texel_write_convert<int>(value.x);
            asm volatile("sust.b.2d.b32.zero [%0, {%1, %2}], %3;"
                         :
                         : "l"(surf.handle), "r"(p.x * (int)(sizeof(int))), "r"(p.y), "r"(v)
                         : "memory");
            break;
        }
        case LCPixelStorage::INT2: {
            int vx = lc_texel_write_convert<int>(value.x);
            int vy = lc_texel_write_convert<int>(value.y);
            asm volatile("sust.b.2d.v2.b32.zero [%0, {%1, %2}], {%3, %4};"
                         :
                         : "l"(surf.handle), "r"(p.x * (int)(sizeof(int2))), "r"(p.y), "r"(vx), "r"(vy)
                         : "memory");
            break;
        }
        case LCPixelStorage::INT4: {
            int vx = lc_texel_write_convert<int>(value.x);
            int vy = lc_texel_write_convert<int>(value.y);
            int vz = lc_texel_write_convert<int>(value.z);
            int vw = lc_texel_write_convert<int>(value.w);
            asm volatile("sust.b.2d.v4.b32.zero [%0, {%1, %2}], {%3, %4, %5, %6};"
                         :
                         : "l"(surf.handle), "r"(p.x * (int)(sizeof(int4))), "r"(p.y), "r"(vx), "r"(vy), "r"(vz), "r"(vw)
                         : "memory");
            break;
        }
        case LCPixelStorage::HALF1: {
            lc_uint v = lc_half_to_bits(lc_texel_write_convert<lc_half>(value.x));
            asm volatile("sust.b.2d.b16.zero [%0, {%1, %2}], %3;"
                         :
                         : "l"(surf.handle), "r"(p.x * (int)(sizeof(lc_half))), "r"(p.y), "r"(v)
                         : "memory");
            break;
        }
        case LCPixelStorage::HALF2: {
            lc_uint vx = lc_half_to_bits(lc_texel_write_convert<lc_half>(value.x));
            lc_uint vy = lc_half_to_bits(lc_texel_write_convert<lc_half>(value.y));
            asm volatile("sust.b.2d.v2.b16.zero [%0, {%1, %2}], {%3, %4};"
                         :
                         : "l"(surf.handle), "r"(p.x * (int)(sizeof(lc_half2))), "r"(p.y), "r"(vx), "r"(vy)
                         : "memory");
            break;
        }
        case LCPixelStorage::HALF4: {
            lc_uint vx = lc_half_to_bits(lc_texel_write_convert<lc_half>(value.x));
            lc_uint vy = lc_half_to_bits(lc_texel_write_convert<lc_half>(value.y));
            lc_uint vz = lc_half_to_bits(lc_texel_write_convert<lc_half>(value.z));
            lc_uint vw = lc_half_to_bits(lc_texel_write_convert<lc_half>(value.w));
            asm volatile("sust.b.2d.v4.b16.zero [%0, {%1, %2}], {%3, %4, %5, %6};"
                         :
                         : "l"(surf.handle), "r"(p.x * (int)(sizeof(lc_half4))), "r"(p.y), "r"(vx), "r"(vy), "r"(vz), "r"(vw)
                         : "memory");
            break;
        }
        case LCPixelStorage::FLOAT1: {
            float v = lc_texel_write_convert<float>(value.x);
            asm volatile("sust.b.2d.b32.zero [%0, {%1, %2}], %3;"
                         :
                         : "l"(surf.handle), "r"(p.x * (int)(sizeof(float))), "r"(p.y), "f"(v)
                         : "memory");
            break;
        }
        case LCPixelStorage::FLOAT2: {
            float vx = lc_texel_write_convert<float>(value.x);
            float vy = lc_texel_write_convert<float>(value.y);
            asm volatile("sust.b.2d.v2.b32.zero [%0, {%1, %2}], {%3, %4};"
                         :
                         : "l"(surf.handle), "r"(p.x * (int)(sizeof(float2))), "r"(p.y), "f"(vx), "f"(vy)
                         : "memory");
            break;
        }
        case LCPixelStorage::FLOAT4: {
            float vx = lc_texel_write_convert<float>(value.x);
            float vy = lc_texel_write_convert<float>(value.y);
            float vz = lc_texel_write_convert<float>(value.z);
            float vw = lc_texel_write_convert<float>(value.w);
            asm volatile("sust.b.2d.v4.b32.zero [%0, {%1, %2}], {%3, %4, %5, %6};"
                         :
                         : "l"(surf.handle), "r"(p.x * (int)(sizeof(float4))), "r"(p.y), "f"(vx), "f"(vy), "f"(vz), "f"(vw)
                         : "memory");
            break;
        }
        default: __builtin_unreachable();
    }
}

template<typename T>
[[nodiscard]] __device__ auto lc_surf3d_read(LCSurface surf, lc_uint3 p) noexcept {
    lc_vec4_t<T> result{0, 0, 0, 0};
    switch (surf.pixel_storage()) {
        case LCPixelStorage::BYTE1: {
            int x;
            asm("suld.b.3d.b8.zero %0, [%1, {%2, %3, %4, %5}];"
                : "=r"(x)
                : "l"(surf.handle), "r"(p.x * (int)sizeof(char)), "r"(p.y), "r"(p.z), "r"(0)
                : "memory");
            result.x = lc_texel_read_convert<T, char>(x);
            break;
        }
        case LCPixelStorage::BYTE2: {
            int x, y;
            asm("suld.b.3d.v2.b8.zero {%0, %1}, [%2, {%3, %4, %5, %6}];"
                : "=r"(x), "=r"(y)
                : "l"(surf.handle), "r"(p.x * (int)sizeof(char2)), "r"(p.y), "r"(p.z), "r"(0)
                : "memory");
            result.x = lc_texel_read_convert<T, char>(x);
            result.y = lc_texel_read_convert<T, char>(y);
            break;
        }
        case LCPixelStorage::BYTE4: {
            int x, y, z, w;
            asm("suld.b.3d.v4.b8.zero {%0, %1, %2, %3}, [%4, {%5, %6, %7, %8}];"
                : "=r"(x), "=r"(y), "=r"(z), "=r"(w)
                : "l"(surf.handle), "r"(p.x * (int)sizeof(char4)), "r"(p.y), "r"(p.z), "r"(0)
                : "memory");
            result.x = lc_texel_read_convert<T, char>(x);
            result.y = lc_texel_read_convert<T, char>(y);
            result.z = lc_texel_read_convert<T, char>(z);
            result.w = lc_texel_read_convert<T, char>(w);
            break;
        }
        case LCPixelStorage::SHORT1: {
            int x;
            asm("suld.b.3d.b16.zero %0, [%1, {%2, %3, %4, %5}];"
                : "=r"(x)
                : "l"(surf.handle), "r"(p.x * (int)sizeof(short)), "r"(p.y), "r"(p.z), "r"(0)
                : "memory");
            result.x = lc_texel_read_convert<T, short>(x);
            break;
        }
        case LCPixelStorage::SHORT2: {
            int x, y;
            asm("suld.b.3d.v2.b16.zero {%0, %1}, [%2, {%3, %4, %5, %6}];"
                : "=r"(x), "=r"(y)
                : "l"(surf.handle), "r"(p.x * (int)sizeof(short2)), "r"(p.y), "r"(p.z), "r"(0)
                : "memory");
            result.x = lc_texel_read_convert<T, short>(x);
            result.y = lc_texel_read_convert<T, short>(y);
            break;
        }
        case LCPixelStorage::SHORT4: {
            int x, y, z, w;
            asm("suld.b.3d.v4.b16.zero {%0, %1, %2, %3}, [%4, {%5, %6, %7, %8}];"
                : "=r"(x), "=r"(y), "=r"(z), "=r"(w)
                : "l"(surf.handle), "r"(p.x * (int)sizeof(short4)), "r"(p.y), "r"(p.z), "r"(0)
                : "memory");
            result.x = lc_texel_read_convert<T, short>(x);
            result.y = lc_texel_read_convert<T, short>(y);
            result.z = lc_texel_read_convert<T, short>(z);
            result.w = lc_texel_read_convert<T, short>(w);
            break;
        }
        case LCPixelStorage::INT1: {
            int x;
            asm("suld.b.3d.b32.zero %0, [%1, {%2, %3, %4, %5}];"
                : "=r"(x)
                : "l"(surf.handle), "r"(p.x * (int)sizeof(int)), "r"(p.y), "r"(p.z), "r"(0)
                : "memory");
            result.x = lc_texel_read_convert<T, int>(x);
            break;
        }
        case LCPixelStorage::INT2: {
            int x, y;
            asm("suld.b.3d.v2.b32.zero {%0, %1}, [%2, {%3, %4, %5, %6}];"
                : "=r"(x), "=r"(y)
                : "l"(surf.handle), "r"(p.x * (int)sizeof(int2)), "r"(p.y), "r"(p.z), "r"(0)
                : "memory");
            result.x = lc_texel_read_convert<T, int>(x);
            result.y = lc_texel_read_convert<T, int>(y);
            break;
        }
        case LCPixelStorage::INT4: {
            int x, y, z, w;
            asm("suld.b.3d.v4.b32.zero {%0, %1, %2, %3}, [%4, {%5, %6, %7, %8}];"
                : "=r"(x), "=r"(y), "=r"(z), "=r"(w)
                : "l"(surf.handle), "r"(p.x * (int)sizeof(int4)), "r"(p.y), "r"(p.z), "r"(0)
                : "memory");
            result.x = lc_texel_read_convert<T, int>(x);
            result.y = lc_texel_read_convert<T, int>(y);
            result.z = lc_texel_read_convert<T, int>(z);
            result.w = lc_texel_read_convert<T, int>(w);
            break;
        }
        case LCPixelStorage::HALF1: {
            lc_uint x;
            asm("suld.b.3d.b16.zero %0, [%1, {%2, %3, %4, %5}];"
                : "=r"(x)
                : "l"(surf.handle), "r"(p.x * (int)sizeof(lc_half)), "r"(p.y), "r"(p.z), "r"(0)
                : "memory");
            result.x = lc_texel_read_convert<T, lc_half>(lc_bits_to_half(static_cast<lc_ushort>(x)));
            break;
        }
        case LCPixelStorage::HALF2: {
            lc_uint x, y;
            asm("suld.b.3d.v2.b16.zero {%0, %1}, [%2, {%3, %4, %5, %6}];"
                : "=r"(x), "=r"(y)
                : "l"(surf.handle), "r"(p.x * (int)sizeof(lc_half2)), "r"(p.y), "r"(p.z), "r"(0)
                : "memory");
            result.x = lc_texel_read_convert<T, lc_half>(lc_bits_to_half(static_cast<lc_ushort>(x)));
            result.y = lc_texel_read_convert<T, lc_half>(lc_bits_to_half(static_cast<lc_ushort>(y)));
            break;
        }
        case LCPixelStorage::HALF4: {
            lc_uint x, y, z, w;
            asm("suld.b.3d.v4.b16.zero {%0, %1, %2, %3}, [%4, {%5, %6, %7, %8}];"
                : "=r"(x), "=r"(y), "=r"(z), "=r"(w)
                : "l"(surf.handle), "r"(p.x * (int)sizeof(lc_half4)), "r"(p.y), "r"(p.z), "r"(0)
                : "memory");
            result.x = lc_texel_read_convert<T, lc_half>(lc_bits_to_half(static_cast<lc_ushort>(x)));
            result.y = lc_texel_read_convert<T, lc_half>(lc_bits_to_half(static_cast<lc_ushort>(y)));
            result.z = lc_texel_read_convert<T, lc_half>(lc_bits_to_half(static_cast<lc_ushort>(z)));
            result.w = lc_texel_read_convert<T, lc_half>(lc_bits_to_half(static_cast<lc_ushort>(w)));
            break;
        }
        case LCPixelStorage::FLOAT1: {
            float x;
            asm("suld.b.3d.b32.zero %0, [%1, {%2, %3, %4, %5}];"
                : "=f"(x)
                : "l"(surf.handle), "r"(p.x * (int)sizeof(float)), "r"(p.y), "r"(p.z), "r"(0)
                : "memory");
            result.x = lc_texel_read_convert<T, float>(x);
            break;
        }
        case LCPixelStorage::FLOAT2: {
            float x, y;
            asm("suld.b.3d.v2.b32.zero {%0, %1}, [%2, {%3, %4, %5, %6}];"
                : "=f"(x), "=f"(y)
                : "l"(surf.handle), "r"(p.x * (int)sizeof(float2)), "r"(p.y), "r"(p.z), "r"(0)
                : "memory");
            result.x = lc_texel_read_convert<T, float>(x);
            result.y = lc_texel_read_convert<T, float>(y);
            break;
        }
        case LCPixelStorage::FLOAT4: {
            float x, y, z, w;
            asm("suld.b.3d.v4.b32.zero {%0, %1, %2, %3}, [%4, {%5, %6, %7, %8}];"
                : "=f"(x), "=f"(y), "=f"(z), "=f"(w)
                : "l"(surf.handle), "r"(p.x * (int)sizeof(float4)), "r"(p.y), "r"(p.z), "r"(0)
                : "memory");
            result.x = lc_texel_read_convert<T, float>(x);
            result.y = lc_texel_read_convert<T, float>(y);
            result.z = lc_texel_read_convert<T, float>(z);
            result.w = lc_texel_read_convert<T, float>(w);
            break;
        }
        default: __builtin_unreachable();
    }
    return result;
}

template<typename T, typename V>
__device__ void lc_surf3d_write(LCSurface surf, lc_uint3 p, V value) noexcept {
    switch (surf.pixel_storage()) {
        case LCPixelStorage::BYTE1: {
            int v = lc_texel_write_convert<char>(value.x);
            asm volatile("sust.b.3d.b8.zero [%0, {%1, %2, %3, %4}], %5;"
                         :
                         : "l"(surf.handle), "r"(p.x * (int)(sizeof(char))), "r"(p.y), "r"(p.z), "r"(0), "r"(v)
                         : "memory");
            break;
        }
        case LCPixelStorage::BYTE2: {
            int vx = lc_texel_write_convert<char>(value.x);
            int vy = lc_texel_write_convert<char>(value.y);
            asm volatile("sust.b.3d.v2.b8.zero [%0, {%1, %2, %3, %4}], {%5, %6};"
                         :
                         : "l"(surf.handle), "r"(p.x * (int)(sizeof(char2))), "r"(p.y), "r"(p.z), "r"(0), "r"(vx), "r"(vy)
                         : "memory");
            break;
        }
        case LCPixelStorage::BYTE4: {
            int vx = lc_texel_write_convert<char>(value.x);
            int vy = lc_texel_write_convert<char>(value.y);
            int vz = lc_texel_write_convert<char>(value.z);
            int vw = lc_texel_write_convert<char>(value.w);
            asm volatile("sust.b.3d.v4.b8.zero [%0, {%1, %2, %3, %4}], {%5, %6, %7, %8};"
                         :
                         : "l"(surf.handle), "r"(p.x * (int)(sizeof(char4))), "r"(p.y), "r"(p.z), "r"(0), "r"(vx), "r"(vy), "r"(vz), "r"(vw)
                         : "memory");
            break;
        }
        case LCPixelStorage::SHORT1: {
            int v = lc_texel_write_convert<short>(value.x);
            asm volatile("sust.b.3d.b16.zero [%0, {%1, %2, %3, %4}], %5;"
                         :
                         : "l"(surf.handle), "r"(p.x * (int)(sizeof(short))), "r"(p.y), "r"(p.z), "r"(0), "r"(v)
                         : "memory");
            break;
        }
        case LCPixelStorage::SHORT2: {
            int vx = lc_texel_write_convert<short>(value.x);
            int vy = lc_texel_write_convert<short>(value.y);
            asm volatile("sust.b.3d.v2.b16.zero [%0, {%1, %2, %3, %4}], {%5, %6};"
                         :
                         : "l"(surf.handle), "r"(p.x * (int)(sizeof(short2))), "r"(p.y), "r"(p.z), "r"(0), "r"(vx), "r"(vy)
                         : "memory");
            break;
        }
        case LCPixelStorage::SHORT4: {
            int vx = lc_texel_write_convert<short>(value.x);
            int vy = lc_texel_write_convert<short>(value.y);
            int vz = lc_texel_write_convert<short>(value.z);
            int vw = lc_texel_write_convert<short>(value.w);
            asm volatile("sust.b.3d.v4.b16.zero [%0, {%1, %2, %3, %4}], {%5, %6, %7, %8};"
                         :
                         : "l"(surf.handle), "r"(p.x * (int)(sizeof(short4))), "r"(p.y), "r"(p.z), "r"(0), "r"(vx), "r"(vy), "r"(vz), "r"(vw)
                         : "memory");
            break;
        }
        case LCPixelStorage::INT1: {
            int v = lc_texel_write_convert<int>(value.x);
            asm volatile("sust.b.3d.b32.zero [%0, {%1, %2, %3, %4}], %5;"
                         :
                         : "l"(surf.handle), "r"(p.x * (int)(sizeof(int))), "r"(p.y), "r"(p.z), "r"(0), "r"(v)
                         : "memory");
            break;
        }
        case LCPixelStorage::INT2: {
            int vx = lc_texel_write_convert<int>(value.x);
            int vy = lc_texel_write_convert<int>(value.y);
            asm volatile("sust.b.3d.v2.b32.zero [%0, {%1, %2, %3, %4}], {%5, %6};"
                         :
                         : "l"(surf.handle), "r"(p.x * (int)(sizeof(int2))), "r"(p.y), "r"(p.z), "r"(0), "r"(vx), "r"(vy)
                         : "memory");
            break;
        }
        case LCPixelStorage::INT4: {
            int vx = lc_texel_write_convert<int>(value.x);
            int vy = lc_texel_write_convert<int>(value.y);
            int vz = lc_texel_write_convert<int>(value.z);
            int vw = lc_texel_write_convert<int>(value.w);
            asm volatile("sust.b.3d.v4.b32.zero [%0, {%1, %2, %3, %4}], {%5, %6, %7, %8};"
                         :
                         : "l"(surf.handle), "r"(p.x * (int)(sizeof(int4))), "r"(p.y), "r"(p.z), "r"(0), "r"(vx), "r"(vy), "r"(vz), "r"(vw)
                         : "memory");
            break;
        }
        case LCPixelStorage::HALF1: {
            lc_uint v = lc_half_to_bits(lc_texel_write_convert<lc_half>(value.x));
            asm volatile("sust.b.3d.b16.zero [%0, {%1, %2, %3, %4}], %5;"
                         :
                         : "l"(surf.handle), "r"(p.x * (int)(sizeof(lc_half))), "r"(p.y), "r"(p.z), "r"(0), "r"(v)
                         : "memory");
            break;
        }
        case LCPixelStorage::HALF2: {
            lc_uint vx = lc_half_to_bits(lc_texel_write_convert<lc_half>(value.x));
            lc_uint vy = lc_half_to_bits(lc_texel_write_convert<lc_half>(value.y));
            asm volatile("sust.b.3d.v2.b16.zero [%0, {%1, %2, %3, %4}], {%5, %6};"
                         :
                         : "l"(surf.handle), "r"(p.x * (int)(sizeof(short2))), "r"(p.y), "r"(p.z), "r"(0), "r"(vx), "r"(vy)
                         : "memory");
            break;
        }
        case LCPixelStorage::HALF4: {
            lc_uint vx = lc_half_to_bits(lc_texel_write_convert<lc_half>(value.x));
            lc_uint vy = lc_half_to_bits(lc_texel_write_convert<lc_half>(value.y));
            lc_uint vz = lc_half_to_bits(lc_texel_write_convert<lc_half>(value.z));
            lc_uint vw = lc_half_to_bits(lc_texel_write_convert<lc_half>(value.w));
            asm volatile("sust.b.3d.v4.b16.zero [%0, {%1, %2, %3, %4}], {%5, %6, %7, %8};"
                         :
                         : "l"(surf.handle), "r"(p.x * (int)(sizeof(lc_half4))), "r"(p.y), "r"(p.z), "r"(0), "r"(vx), "r"(vy), "r"(vz), "r"(vw)
                         : "memory");
            break;
        }
        case LCPixelStorage::FLOAT1: {
            float v = lc_texel_write_convert<float>(value.x);
            asm volatile("sust.b.3d.b32.zero [%0, {%1, %2, %3, %4}], %5;"
                         :
                         : "l"(surf.handle), "r"(p.x * (int)(sizeof(float))), "r"(p.y), "r"(p.z), "r"(0), "f"(v)
                         : "memory");
            break;
        }
        case LCPixelStorage::FLOAT2: {
            float vx = lc_texel_write_convert<float>(value.x);
            float vy = lc_texel_write_convert<float>(value.y);
            asm volatile("sust.b.3d.v2.b32.zero [%0, {%1, %2, %3, %4}], {%5, %6};"
                         :
                         : "l"(surf.handle), "r"(p.x * (int)(sizeof(float2))), "r"(p.y), "r"(p.z), "r"(0), "f"(vx), "f"(vy)
                         : "memory");
            break;
        }
        case LCPixelStorage::FLOAT4: {
            float vx = lc_texel_write_convert<float>(value.x);
            float vy = lc_texel_write_convert<float>(value.y);
            float vz = lc_texel_write_convert<float>(value.z);
            float vw = lc_texel_write_convert<float>(value.w);
            asm volatile("sust.b.3d.v4.b32.zero [%0, {%1, %2, %3, %4}], {%5, %6, %7, %8};"
                         :
                         : "l"(surf.handle), "r"(p.x * (int)(sizeof(float4))), "r"(p.y), "r"(p.z), "r"(0), "f"(vx), "f"(vy), "f"(vz), "f"(vw)
                         : "memory");
            break;
        }
        default: __builtin_unreachable();
    }
}

template<typename T>
struct LCTexture2D {
    LCSurface surface;
};

template<typename T>
struct LCTexture3D {
    LCSurface surface;
};

template<typename T>
[[nodiscard]] __device__ auto lc_texture_size(LCTexture2D<T> tex) noexcept {
    // size is packed in the storage field: [0:15]=w, [16:31]=h, [32:47]=d, [48:55]=pixel_storage
    auto packed = tex.surface.storage;
    lc_uint2 size;
    size.x = static_cast<lc_uint>(packed & 0xFFFFu);
    size.y = static_cast<lc_uint>((packed >> 16u) & 0xFFFFu);
    return size;
}

template<typename T>
[[nodiscard]] __device__ auto lc_texture_size(LCTexture3D<T> tex) noexcept {
    // size is packed in the storage field: [0:15]=w, [16:31]=h, [32:47]=d, [48:55]=pixel_storage
    auto packed = tex.surface.storage;
    lc_uint3 size;
    size.x = static_cast<lc_uint>(packed & 0xFFFFu);
    size.y = static_cast<lc_uint>((packed >> 16u) & 0xFFFFu);
    size.z = static_cast<lc_uint>((packed >> 32u) & 0xFFFFu);
    return size;
}

template<typename T>
[[nodiscard]] __device__ auto lc_texture_read(LCTexture2D<T> tex, lc_uint2 p) noexcept {
    return lc_surf2d_read<T>(tex.surface, p);
}

template<typename T>
[[nodiscard]] __device__ auto lc_texture_read(LCTexture3D<T> tex, lc_uint3 p) noexcept {
    return lc_surf3d_read<T>(tex.surface, p);
}

template<typename T, typename V>
__device__ void lc_texture_write(LCTexture2D<T> tex, lc_uint2 p, V value) noexcept {
    lc_surf2d_write<T>(tex.surface, p, value);
}

template<typename T, typename V>
__device__ void lc_texture_write(LCTexture3D<T> tex, lc_uint3 p, V value) noexcept {
    lc_surf3d_write<T>(tex.surface, p, value);
}

template<typename T>
[[nodiscard]] __device__ auto lc_texture_read(LCTexture2D<T> tex, lc_int2 p) noexcept {
    return lc_texture_read(tex, lc_make_uint2(p));
}

template<typename T>
[[nodiscard]] __device__ auto lc_texture_read(LCTexture3D<T> tex, lc_int3 p) noexcept {
    return lc_texture_read(tex, lc_make_uint3(p));
}

[[nodiscard]] __device__ inline unsigned long long lc_surface_tex_handle(
    LCSurface surf, lc_uint filter, lc_uint address) noexcept {
    if (surf.sampler_table != 0ull) {
        const auto *table = reinterpret_cast<const unsigned long long *>(surf.sampler_table);
        lc_assume(__isGlobal(table));
        return table[((filter & 3u) << 2u) | (address & 3u)];
    }
    return surf.single_tex;
}

[[nodiscard]] __device__ inline auto lc_tex2d_sample_handle(unsigned long long t, lc_float2 p) noexcept {
    auto v = lc_make_float4();
    asm("tex.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(t), "f"(p.x), "f"(p.y));
    return v;
}

[[nodiscard]] __device__ inline auto lc_tex3d_sample_handle(unsigned long long t, lc_float3 p) noexcept {
    auto v = lc_make_float4();
    asm("tex.3d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %8}];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(t), "f"(p.x), "f"(p.y), "f"(p.z), "f"(0.f));
    return v;
}

[[nodiscard]] __device__ inline auto lc_tex2d_sample_level_handle(unsigned long long t, lc_float2 p, float level) noexcept {
    auto v = lc_make_float4();
    asm("tex.level.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], %7;"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(t), "f"(p.x), "f"(p.y), "f"(level));
    return v;
}

[[nodiscard]] __device__ inline auto lc_tex3d_sample_level_handle(unsigned long long t, lc_float3 p, float level) noexcept {
    auto v = lc_make_float4();
    asm("tex.level.3d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %8}], %9;"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(t), "f"(p.x), "f"(p.y), "f"(p.z), "f"(0.f), "f"(level));
    return v;
}

[[nodiscard]] __device__ inline auto lc_tex2d_sample_grad_handle(unsigned long long t, lc_float2 p, lc_float2 dx, lc_float2 dy) noexcept {
    auto v = lc_make_float4();
    asm("tex.grad.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8}, {%9, %10};"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(t), "f"(p.x), "f"(p.y), "f"(dx.x), "f"(dx.y), "f"(dy.x), "f"(dy.y));
    return v;
}

[[nodiscard]] __device__ inline auto lc_tex3d_sample_grad_handle(unsigned long long t, lc_float3 p, lc_float3 dx, lc_float3 dy) noexcept {
    auto v = lc_make_float4();
    asm("tex.grad.3d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %8}], {%9, %10, %11, %12}, {%13, %14, %15, %16};"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(t), "f"(p.x), "f"(p.y), "f"(p.z), "f"(0.f),
          "f"(dx.x), "f"(dx.y), "f"(dx.z), "f"(0.f),
          "f"(dy.x), "f"(dy.y), "f"(dy.z), "f"(0.f));
    return v;
}

[[nodiscard]] __device__ inline float lc_texture_gradient_level(lc_float2 size, lc_float2 dx, lc_float2 dy) noexcept {
    auto sx = dx * size;
    auto sy = dy * size;
    auto rho2 = fmaxf(lc_dot(sx, sx), lc_dot(sy, sy));
    return 0.5f * log2f(fmaxf(rho2, 1.0f));
}

[[nodiscard]] __device__ inline float lc_texture_gradient_level(lc_float3 size, lc_float3 dx, lc_float3 dy) noexcept {
    auto sx = dx * size;
    auto sy = dy * size;
    auto rho2 = fmaxf(lc_dot(sx, sx), lc_dot(sy, sy));
    return 0.5f * log2f(fmaxf(rho2, 1.0f));
}

[[nodiscard]] __device__ inline float lc_tex2d_gradient_level_handle(unsigned long long t, lc_float2 dx, lc_float2 dy) noexcept {
    lc_uint2 size;
    asm("txq.width.b32 %0, [%1];" : "=r"(size.x) : "l"(t));
    asm("txq.height.b32 %0, [%1];" : "=r"(size.y) : "l"(t));
    return lc_texture_gradient_level(lc_make_float2(size), dx, dy);
}

[[nodiscard]] __device__ inline float lc_tex3d_gradient_level_handle(unsigned long long t, lc_float3 dx, lc_float3 dy) noexcept {
    lc_uint3 size;
    asm("txq.width.b32 %0, [%1];" : "=r"(size.x) : "l"(t));
    asm("txq.height.b32 %0, [%1];" : "=r"(size.y) : "l"(t));
    asm("txq.depth.b32 %0, [%1];" : "=r"(size.z) : "l"(t));
    return lc_texture_gradient_level(lc_make_float3(size), dx, dy);
}

template<typename T>
[[nodiscard]] __device__ inline lc_float4 lc_texture_sample2d(LCTexture2D<T> tex, lc_float2 uv, lc_uint filter, lc_uint address) noexcept {
    auto t = lc_surface_tex_handle(tex.surface, filter, address);
    auto base = tex.surface.base_level();
    return base == 0u ? lc_tex2d_sample_handle(t, uv) :
                        lc_tex2d_sample_level_handle(t, uv, static_cast<float>(base));
}

template<typename T>
[[nodiscard]] __device__ inline lc_float4 lc_texture_sample2d_level(LCTexture2D<T> tex, lc_float2 uv, float level, lc_uint filter, lc_uint address) noexcept {
    auto t = lc_surface_tex_handle(tex.surface, filter, address);
    return lc_tex2d_sample_level_handle(t, uv, level + static_cast<float>(tex.surface.base_level()));
}

template<typename T>
[[nodiscard]] __device__ inline lc_float4 lc_texture_sample2d_grad(LCTexture2D<T> tex, lc_float2 uv, lc_float2 ddx, lc_float2 ddy, lc_uint filter, lc_uint address) noexcept {
    auto t = lc_surface_tex_handle(tex.surface, filter, address);
    auto base = tex.surface.base_level();
    auto scale = exp2f(static_cast<float>(base));
    auto level = lc_texture_gradient_level(
        lc_make_float2(lc_texture_size(tex)), ddx * scale, ddy * scale);
    return lc_tex2d_sample_level_handle(t, uv, level + static_cast<float>(base));
}

template<typename T>
[[nodiscard]] __device__ inline lc_float4 lc_texture_sample2d_grad_level(LCTexture2D<T> tex, lc_float2 uv, lc_float2 ddx, lc_float2 ddy, float level, lc_uint filter, lc_uint address) noexcept {
    auto t = lc_surface_tex_handle(tex.surface, filter, address);
    auto base = tex.surface.base_level();
    auto scale = exp2f(static_cast<float>(base));
    auto gradient = lc_texture_gradient_level(
        lc_make_float2(lc_texture_size(tex)), ddx * scale, ddy * scale);
    return lc_tex2d_sample_level_handle(t, uv, fmaxf(level, gradient) + static_cast<float>(base));
}

template<typename T>
[[nodiscard]] __device__ inline lc_float4 lc_texture_sample3d(LCTexture3D<T> tex, lc_float3 uvw, lc_uint filter, lc_uint address) noexcept {
    auto t = lc_surface_tex_handle(tex.surface, filter, address);
    auto base = tex.surface.base_level();
    return base == 0u ? lc_tex3d_sample_handle(t, uvw) :
                        lc_tex3d_sample_level_handle(t, uvw, static_cast<float>(base));
}

template<typename T>
[[nodiscard]] __device__ inline lc_float4 lc_texture_sample3d_level(LCTexture3D<T> tex, lc_float3 uvw, float level, lc_uint filter, lc_uint address) noexcept {
    auto t = lc_surface_tex_handle(tex.surface, filter, address);
    return lc_tex3d_sample_level_handle(t, uvw, level + static_cast<float>(tex.surface.base_level()));
}

template<typename T>
[[nodiscard]] __device__ inline lc_float4 lc_texture_sample3d_grad(LCTexture3D<T> tex, lc_float3 uvw, lc_float3 ddx, lc_float3 ddy, lc_uint filter, lc_uint address) noexcept {
    auto t = lc_surface_tex_handle(tex.surface, filter, address);
    auto base = tex.surface.base_level();
    auto scale = exp2f(static_cast<float>(base));
    auto level = lc_texture_gradient_level(
        lc_make_float3(lc_texture_size(tex)), ddx * scale, ddy * scale);
    return lc_tex3d_sample_level_handle(t, uvw, level + static_cast<float>(base));
}

template<typename T>
[[nodiscard]] __device__ inline lc_float4 lc_texture_sample3d_grad_level(LCTexture3D<T> tex, lc_float3 uvw, lc_float3 ddx, lc_float3 ddy, float level, lc_uint filter, lc_uint address) noexcept {
    auto t = lc_surface_tex_handle(tex.surface, filter, address);
    auto base = tex.surface.base_level();
    auto scale = exp2f(static_cast<float>(base));
    auto gradient = lc_texture_gradient_level(
        lc_make_float3(lc_texture_size(tex)), ddx * scale, ddy * scale);
    return lc_tex3d_sample_level_handle(t, uvw, fmaxf(level, gradient) + static_cast<float>(base));
}

template<typename T, typename V>
__device__ void lc_texture_write(LCTexture2D<T> tex, lc_int2 p, V value) noexcept {
    lc_texture_write(tex, lc_make_uint2(p), value);
}

template<typename T, typename V>
__device__ void lc_texture_write(LCTexture3D<T> tex, lc_int3 p, V value) noexcept {
    lc_texture_write(tex, lc_make_uint3(p), value);
}

struct alignas(16) LCBindlessSlot {
    void *__restrict__ buffer;
    size_t buffer_size;
    unsigned long long tex2d;
    unsigned long long tex3d;
};

struct alignas(16) LCBindlessArray {
    const LCBindlessSlot *__restrict__ slots;
    size_t capacity;
};

template<typename T = unsigned char>
[[nodiscard]] __device__ auto lc_bindless_buffer_size(LCBindlessArray array, lc_uint index) noexcept {
    lc_assume(__isGlobal(array.slots));
    return array.slots[index].buffer_size / sizeof(T);
}

[[nodiscard]] __device__ auto lc_bindless_buffer_size(LCBindlessArray array, lc_uint index, lc_uint stride) noexcept {
    lc_assume(__isGlobal(array.slots));
    return array.slots[index].buffer_size / stride;
}

template<typename T>
[[nodiscard]] __device__ T *lc_bindless_buffer(LCBindlessArray array, lc_uint index) noexcept {
    lc_assume(__isGlobal(array.slots));
    auto buffer = static_cast<const T *>(array.slots[index].buffer);
    lc_assume(__isGlobal(buffer));
    return buffer;
}

template<typename T>
[[nodiscard]] __device__ T lc_bindless_buffer_read(LCBindlessArray array, lc_uint index, lc_ulong i) noexcept {
    lc_assume(__isGlobal(array.slots));
    auto buffer = static_cast<const T *>(array.slots[index].buffer);
    lc_assume(__isGlobal(buffer));
#ifdef LUISA_DEBUG
    lc_check_in_bounds(i, lc_bindless_buffer_size<T>(array, index));
#endif
    return buffer[i];
}

template<typename T>
__device__ void lc_bindless_buffer_write(LCBindlessArray array, lc_uint index, lc_ulong i, T value) noexcept {
    lc_assume(__isGlobal(array.slots));
    auto buffer = static_cast<T *>(array.slots[index].buffer);
    lc_assume(__isGlobal(buffer));
#ifdef LUISA_DEBUG
    lc_check_in_bounds(i, lc_bindless_buffer_size<T>(array, index));
#endif
    buffer[i] = value;
}

[[nodiscard]] __device__ auto lc_bindless_buffer_type(LCBindlessArray array, lc_uint index) noexcept {
    return 0ull;// TODO
}

[[nodiscard]] __device__ auto lc_bindless_buffer_address(LCBindlessArray array, lc_uint index) noexcept {
    lc_assume(__isGlobal(array.slots));
    auto buffer = static_cast<const char *>(array.slots[index].buffer);
    lc_assume(__isGlobal(buffer));
    return reinterpret_cast<lc_ulong>(buffer);
}

template<typename T>
[[nodiscard]] __device__ T lc_bindless_byte_buffer_read(LCBindlessArray array, lc_uint index, lc_ulong offset) noexcept {
    lc_assume(__isGlobal(array.slots));
    auto buffer = static_cast<const char *>(array.slots[index].buffer);
    lc_assume(__isGlobal(buffer));
#ifdef LUISA_DEBUG
    lc_check_in_bounds(offset + sizeof(T), lc_bindless_buffer_size<char>(array, index) + 1u);
#endif
    return *reinterpret_cast<const T *>(buffer + offset);
}

template<typename T>
__device__ void lc_bindless_byte_buffer_write(LCBindlessArray array, lc_uint index, lc_ulong offset, T value) noexcept {
    lc_assume(__isGlobal(array.slots));
    auto buffer = static_cast<const char *>(array.slots[index].buffer);
    lc_assume(__isGlobal(buffer));
#ifdef LUISA_DEBUG
    lc_check_in_bounds(offset + sizeof(T), lc_bindless_buffer_size<char>(array, index) + 1u);
#endif
    *reinterpret_cast<const T *>(buffer + offset) = value;
}

[[nodiscard]] __device__ inline unsigned long long lc_bindless_texture_handle2d_sampler(
    LCBindlessArray array, lc_uint index, lc_uint filter, lc_uint address) noexcept {
    lc_assume(__isGlobal(array.slots));
    const auto *tables = reinterpret_cast<const unsigned long long *const *>(array.slots + array.capacity);
    const auto *table = tables[index];
    lc_assume(__isGlobal(table));
    return table[((filter & 3u) << 2u) | (address & 3u)];
}

[[nodiscard]] __device__ inline unsigned long long lc_bindless_texture_handle3d_sampler(
    LCBindlessArray array, lc_uint index, lc_uint filter, lc_uint address) noexcept {
    lc_assume(__isGlobal(array.slots));
    const auto *tables = reinterpret_cast<const unsigned long long *const *>(array.slots + array.capacity) + array.capacity;
    const auto *table = tables[index];
    lc_assume(__isGlobal(table));
    return table[((filter & 3u) << 2u) | (address & 3u)];
}

[[nodiscard]] __device__ auto lc_bindless_texture_sample2d(LCBindlessArray array, lc_uint index, lc_float2 p) noexcept {
    lc_assume(__isGlobal(array.slots));
    return lc_tex2d_sample_handle(array.slots[index].tex2d, p);
}

[[nodiscard]] __device__ auto lc_bindless_texture_sample3d(LCBindlessArray array, lc_uint index, lc_float3 p) noexcept {
    lc_assume(__isGlobal(array.slots));
    return lc_tex3d_sample_handle(array.slots[index].tex3d, p);
}

[[nodiscard]] __device__ auto lc_bindless_texture_sample2d_level(LCBindlessArray array, lc_uint index, lc_float2 p, float level) noexcept {
    lc_assume(__isGlobal(array.slots));
    return lc_tex2d_sample_level_handle(array.slots[index].tex2d, p, level);
}

[[nodiscard]] __device__ auto lc_bindless_texture_sample3d_level(LCBindlessArray array, lc_uint index, lc_float3 p, float level) noexcept {
    lc_assume(__isGlobal(array.slots));
    return lc_tex3d_sample_level_handle(array.slots[index].tex3d, p, level);
}

[[nodiscard]] __device__ auto lc_bindless_texture_sample2d_grad(LCBindlessArray array, lc_uint index, lc_float2 p, lc_float2 dx, lc_float2 dy) noexcept {
    lc_assume(__isGlobal(array.slots));
    return lc_tex2d_sample_grad_handle(array.slots[index].tex2d, p, dx, dy);
}

[[nodiscard]] __device__ auto lc_bindless_texture_sample3d_grad(LCBindlessArray array, lc_uint index, lc_float3 p, lc_float3 dx, lc_float3 dy) noexcept {
    lc_assume(__isGlobal(array.slots));
    return lc_tex3d_sample_grad_handle(array.slots[index].tex3d, p, dx, dy);
}

[[nodiscard]] __device__ auto lc_bindless_texture_sample2d_grad_level(LCBindlessArray array, lc_uint index, lc_float2 p, lc_float2 dx, lc_float2 dy, float level) noexcept {
    lc_assume(__isGlobal(array.slots));
    auto t = array.slots[index].tex2d;
    auto gradient = lc_tex2d_gradient_level_handle(t, dx, dy);
    return lc_tex2d_sample_level_handle(t, p, fmaxf(level, gradient));
}

[[nodiscard]] __device__ auto lc_bindless_texture_sample3d_grad_level(LCBindlessArray array, lc_uint index, lc_float3 p, lc_float3 dx, lc_float3 dy, float level) noexcept {
    lc_assume(__isGlobal(array.slots));
    auto t = array.slots[index].tex3d;
    auto gradient = lc_tex3d_gradient_level_handle(t, dx, dy);
    return lc_tex3d_sample_level_handle(t, p, fmaxf(level, gradient));
}

[[nodiscard]] __device__ auto lc_bindless_texture_sample2d_sampler(LCBindlessArray array, lc_uint index, lc_float2 p, lc_uint filter, lc_uint address) noexcept {
    return lc_tex2d_sample_handle(lc_bindless_texture_handle2d_sampler(array, index, filter, address), p);
}

[[nodiscard]] __device__ auto lc_bindless_texture_sample3d_sampler(LCBindlessArray array, lc_uint index, lc_float3 p, lc_uint filter, lc_uint address) noexcept {
    return lc_tex3d_sample_handle(lc_bindless_texture_handle3d_sampler(array, index, filter, address), p);
}

[[nodiscard]] __device__ auto lc_bindless_texture_sample2d_level_sampler(LCBindlessArray array, lc_uint index, lc_float2 p, float level, lc_uint filter, lc_uint address) noexcept {
    return lc_tex2d_sample_level_handle(lc_bindless_texture_handle2d_sampler(array, index, filter, address), p, level);
}

[[nodiscard]] __device__ auto lc_bindless_texture_sample3d_level_sampler(LCBindlessArray array, lc_uint index, lc_float3 p, float level, lc_uint filter, lc_uint address) noexcept {
    return lc_tex3d_sample_level_handle(lc_bindless_texture_handle3d_sampler(array, index, filter, address), p, level);
}

[[nodiscard]] __device__ auto lc_bindless_texture_sample2d_grad_sampler(LCBindlessArray array, lc_uint index, lc_float2 p, lc_float2 dx, lc_float2 dy, lc_uint filter, lc_uint address) noexcept {
    return lc_tex2d_sample_grad_handle(lc_bindless_texture_handle2d_sampler(array, index, filter, address), p, dx, dy);
}

[[nodiscard]] __device__ auto lc_bindless_texture_sample3d_grad_sampler(LCBindlessArray array, lc_uint index, lc_float3 p, lc_float3 dx, lc_float3 dy, lc_uint filter, lc_uint address) noexcept {
    return lc_tex3d_sample_grad_handle(lc_bindless_texture_handle3d_sampler(array, index, filter, address), p, dx, dy);
}

[[nodiscard]] __device__ auto lc_bindless_texture_sample2d_grad_level_sampler(LCBindlessArray array, lc_uint index, lc_float2 p, lc_float2 dx, lc_float2 dy, float level, lc_uint filter, lc_uint address) noexcept {
    auto t = lc_bindless_texture_handle2d_sampler(array, index, filter, address);
    auto gradient = lc_tex2d_gradient_level_handle(t, dx, dy);
    return lc_tex2d_sample_level_handle(t, p, fmaxf(level, gradient));
}

[[nodiscard]] __device__ auto lc_bindless_texture_sample3d_grad_level_sampler(LCBindlessArray array, lc_uint index, lc_float3 p, lc_float3 dx, lc_float3 dy, float level, lc_uint filter, lc_uint address) noexcept {
    auto t = lc_bindless_texture_handle3d_sampler(array, index, filter, address);
    auto gradient = lc_tex3d_gradient_level_handle(t, dx, dy);
    return lc_tex3d_sample_level_handle(t, p, fmaxf(level, gradient));
}

[[nodiscard]] __device__ auto lc_bindless_texture_size2d(LCBindlessArray array, lc_uint index) noexcept {
    lc_assume(__isGlobal(array.slots));
    auto t = array.slots[index].tex2d;
    auto s = lc_make_uint2();
    asm("txq.width.b32 %0, [%1];"
        : "=r"(s.x)
        : "l"(t));
    asm("txq.height.b32 %0, [%1];"
        : "=r"(s.y)
        : "l"(t));
    return s;
}

[[nodiscard]] __device__ auto lc_bindless_texture_size3d(LCBindlessArray array, lc_uint index) noexcept {
    lc_assume(__isGlobal(array.slots));
    auto t = array.slots[index].tex3d;
    auto s = lc_make_uint3();
    asm("txq.width.b32 %0, [%1];"
        : "=r"(s.x)
        : "l"(t));
    asm("txq.height.b32 %0, [%1];"
        : "=r"(s.y)
        : "l"(t));
    asm("txq.depth.b32 %0, [%1];"
        : "=r"(s.z)
        : "l"(t));
    return s;
}

[[nodiscard]] __device__ auto lc_bindless_texture_size2d_level(LCBindlessArray array, lc_uint index, lc_uint level) noexcept {
    lc_assume(__isGlobal(array.slots));
    auto s = lc_bindless_texture_size2d(array, index);
    return lc_max(s >> level, lc_make_uint2(1u));
}

[[nodiscard]] __device__ auto lc_bindless_texture_size3d_level(LCBindlessArray array, lc_uint index, lc_uint level) noexcept {
    lc_assume(__isGlobal(array.slots));
    auto s = lc_bindless_texture_size3d(array, index);
    return lc_max(s >> level, lc_make_uint3(1u));
}

[[nodiscard]] __device__ auto lc_bindless_texture_read2d(LCBindlessArray array, lc_uint index, lc_uint2 p) noexcept {
    lc_assume(__isGlobal(array.slots));
    auto t = array.slots[index].tex2d;
    auto v = lc_make_float4();
    asm("tex.2d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6}];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(t), "r"(p.x), "r"(p.y));
    return v;
}

[[nodiscard]] __device__ auto lc_bindless_texture_read3d(LCBindlessArray array, lc_uint index, lc_uint3 p) noexcept {
    lc_assume(__isGlobal(array.slots));
    auto t = array.slots[index].tex3d;
    auto v = lc_make_float4();
    asm("tex.3d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %8}];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(t), "r"(p.x), "r"(p.y), "r"(p.z), "r"(0u));
    return v;
}

[[nodiscard]] __device__ auto lc_bindless_texture_read2d_level(LCBindlessArray array, lc_uint index, lc_uint2 p, lc_uint level) noexcept {
    lc_assume(__isGlobal(array.slots));
    auto t = array.slots[index].tex2d;
    auto v = lc_make_float4();
    asm("tex.level.2d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6}], %7;"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(t), "r"(p.x), "r"(p.y), "r"(level));
    return v;
}

[[nodiscard]] __device__ auto lc_bindless_texture_read3d_level(LCBindlessArray array, lc_uint index, lc_uint3 p, lc_uint level) noexcept {
    lc_assume(__isGlobal(array.slots));
    auto t = array.slots[index].tex3d;
    auto v = lc_make_float4();
    asm("tex.level.3d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %8}], %9;"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(t), "r"(p.x), "r"(p.y), "r"(p.z), "r"(0u), "r"(level));
    return v;
}

struct alignas(16) LCRay {
    lc_array<float, 3> m0;// origin
    float m1;             // t_min
    lc_array<float, 3> m2;// direction
    float m3;             // t_max
};

struct alignas(8) LCTriangleHit {
    lc_uint m0;  // instance index
    lc_uint m1;  // primitive index
    lc_float2 m2;// barycentric coordinates
    lc_float m3; // t_hit
};

struct LCProceduralHit {
    lc_uint m0;// instance index
    lc_uint m1;// primitive index
};

enum struct LCHitType {
    MISS = 0,
    BUILTIN = 1,
    PROCEDURAL = 2,
};

struct LCCommittedHit {
    lc_uint m0;  // instance index
    lc_uint m1;  // primitive index
    lc_float2 m2;// baricentric coordinates
    lc_uint m3;  // hit type
    lc_float m4; // t_hit
};

static_assert(sizeof(LCCommittedHit) == 24u, "LCCommittedHit size mismatch");
static_assert(alignof(LCCommittedHit) == 8u, "LCCommittedHit align mismatch");

struct alignas(16) LCMotionSRT {
    lc_array<lc_float, 3> m0;// pivot
    lc_array<lc_float, 4> m1;// quaternion
    lc_array<lc_float, 3> m2;// scale
    lc_array<lc_float, 3> m3;// shear
    lc_array<lc_float, 3> m4;// translation
};

static_assert(sizeof(LCMotionSRT) == 64u, "LCMotionSRT size mismatch");
static_assert(alignof(LCMotionSRT) == 16u, "LCMotionSRT align mismatch");

struct LCMotionOptions {
    unsigned short count;
    unsigned short flags;
    float time_start;
    float time_end;
};

struct alignas(16) LCMotionTransformBuffer {
    unsigned long long child;
    LCMotionOptions options;
    unsigned int pad[3];
};

static_assert(sizeof(LCMotionTransformBuffer) == 32u, "LCMotionTransformBuffer size mismatch");

struct alignas(16) LCSRTData {
    float sx, a, b, pvx, sy, c, pvy, sz, pvz, qx, qy, qz, qw, tx, ty, tz;
};

static_assert(sizeof(LCSRTData) == 64u, "LCSRTData size mismatch");

struct alignas(16) LCMatrixData {
    float m[12];
};

static_assert(sizeof(LCMatrixData) == 48u, "LCMatrixData size mismatch");

enum LCInstanceFlags : lc_uint {
    LC_INSTANCE_FLAG_NONE = 0u,
    LC_INSTANCE_FLAG_DISABLE_TRIANGLE_FACE_CULLING = 1u << 0u,
    LC_INSTANCE_FLAG_FLIP_TRIANGLE_FACING = 1u << 1u,
    LC_INSTANCE_FLAG_DISABLE_ANYHIT = 1u << 2u,
    LC_INSTANCE_FLAG_ENFORCE_ANYHIT = 1u << 3u,
};

struct alignas(16) LCAccelInstance {
    lc_array<lc_float4, 3> m;
    lc_uint user_id;
    lc_uint sbt_offset;
    lc_uint mask;
    lc_uint flags;
    unsigned long long handle;
    lc_uint pad[2];
};

struct alignas(16u) LCAccel {
    unsigned long long handle;
    LCAccelInstance *instances;
    lc_uint instance_count;
};

static_assert(sizeof(LCAccel) == 32u, "LCAccel size mismatch");

template<typename T>
[[nodiscard]] __device__ T *lc_instance_motion_data(LCAccel accel, lc_uint inst_index, lc_uint key_index) noexcept {
    lc_assume(__isGlobal(accel.instances));
    auto handle = accel.instances[inst_index].handle;
    auto buffer = reinterpret_cast<LCMotionTransformBuffer *>(handle & ~0x0full);
#ifdef LUISA_DEBUG
    lc_check_in_bounds(key_index, buffer->options.count);
#endif
    return reinterpret_cast<T *>(buffer + 1) + key_index;
}

[[nodiscard]] __device__ lc_float4x4 lc_accel_instance_motion_matrix(LCAccel accel, lc_uint inst_index, lc_uint key_index) noexcept {
    auto m = *lc_instance_motion_data<LCMatrixData>(accel, inst_index, key_index);
    return lc_make_float4x4(
        m.m[0], m.m[4], m.m[8], 0.0f,
        m.m[1], m.m[5], m.m[9], 0.0f,
        m.m[2], m.m[6], m.m[10], 0.0f,
        m.m[3], m.m[7], m.m[11], 1.0f);
}

[[nodiscard]] __device__ LCMotionSRT lc_accel_instance_motion_srt(LCAccel accel, lc_uint inst_index, lc_uint key_index) noexcept {
    auto srt = *lc_instance_motion_data<LCSRTData>(accel, inst_index, key_index);
    LCMotionSRT result;
    result.m0[0] = srt.pvx;
    result.m0[1] = srt.pvy;
    result.m0[2] = srt.pvz;
    result.m1[0] = srt.qx;
    result.m1[1] = srt.qy;
    result.m1[2] = srt.qz;
    result.m1[3] = srt.qw;
    result.m2[0] = srt.sx;
    result.m2[1] = srt.sy;
    result.m2[2] = srt.sz;
    result.m3[0] = srt.a;
    result.m3[1] = srt.b;
    result.m3[2] = srt.c;
    result.m4[0] = srt.tx;
    result.m4[1] = srt.ty;
    result.m4[2] = srt.tz;
    return result;
}

__device__ void lc_accel_set_instance_motion_matrix(LCAccel accel, lc_uint inst_index, lc_uint key_index, lc_float4x4 m) noexcept {
    LCMatrixData data;
    data.m[0] = m[0][0];
    data.m[1] = m[1][0];
    data.m[2] = m[2][0];
    data.m[3] = m[3][0];
    data.m[4] = m[0][1];
    data.m[5] = m[1][1];
    data.m[6] = m[2][1];
    data.m[7] = m[3][1];
    data.m[8] = m[0][2];
    data.m[9] = m[1][2];
    data.m[10] = m[2][2];
    data.m[11] = m[3][2];
    *lc_instance_motion_data<LCMatrixData>(accel, inst_index, key_index) = data;
}

__device__ void lc_accel_set_instance_motion_srt(LCAccel accel, lc_uint inst_index, lc_uint key_index, LCMotionSRT srt) noexcept {
    LCSRTData data;
    data.sx = srt.m2[0];
    data.sy = srt.m2[1];
    data.sz = srt.m2[2];
    data.pvx = srt.m0[0];
    data.pvy = srt.m0[1];
    data.pvz = srt.m0[2];
    data.qx = srt.m1[0];
    data.qy = srt.m1[1];
    data.qz = srt.m1[2];
    data.qw = srt.m1[3];
    data.a = srt.m3[0];
    data.b = srt.m3[1];
    data.c = srt.m3[2];
    data.tx = srt.m4[0];
    data.ty = srt.m4[1];
    data.tz = srt.m4[2];
    *lc_instance_motion_data<LCSRTData>(accel, inst_index, key_index) = data;
}

[[nodiscard]] __device__ lc_uint lc_accel_instance_count(LCAccel accel) noexcept {
    return accel.instance_count;
}

[[nodiscard]] __device__ auto lc_accel_instance_transform(LCAccel accel, lc_uint instance_id) noexcept {
    lc_assume(__isGlobal(accel.instances));
    auto m = accel.instances[instance_id].m;
    return lc_make_float4x4(
        m[0].x, m[1].x, m[2].x, 0.0f,
        m[0].y, m[1].y, m[2].y, 0.0f,
        m[0].z, m[1].z, m[2].z, 0.0f,
        m[0].w, m[1].w, m[2].w, 1.0f);
}

[[nodiscard]] __device__ auto lc_accel_instance_user_id(LCAccel accel, lc_uint instance_id) noexcept {
    lc_assume(__isGlobal(accel.instances));
    return accel.instances[instance_id].user_id;
}

[[nodiscard]] __device__ auto lc_accel_instance_visibility(LCAccel accel, lc_uint index) noexcept {
    lc_assume(__isGlobal(accel.instances));
    return accel.instances[index].mask;
}

__device__ void lc_accel_set_instance_transform(LCAccel accel, lc_uint index, lc_float4x4 m) noexcept {
    lc_assume(__isGlobal(accel.instances));
    lc_array<lc_float4, 3> p;
    p[0].x = m[0][0];
    p[0].y = m[1][0];
    p[0].z = m[2][0];
    p[0].w = m[3][0];
    p[1].x = m[0][1];
    p[1].y = m[1][1];
    p[1].z = m[2][1];
    p[1].w = m[3][1];
    p[2].x = m[0][2];
    p[2].y = m[1][2];
    p[2].z = m[2][2];
    p[2].w = m[3][2];
    accel.instances[index].m = p;
}

__device__ void lc_accel_set_instance_visibility(LCAccel accel, lc_uint index, lc_uint mask) noexcept {
    lc_assume(__isGlobal(accel.instances));
    accel.instances[index].mask = mask & 0xffu;
}

__device__ void lc_accel_set_instance_opacity(LCAccel accel, lc_uint index, bool opaque) noexcept {
    lc_assume(__isGlobal(accel.instances));
    auto flags = accel.instances[index].flags;
    flags &= ~(LC_INSTANCE_FLAG_DISABLE_ANYHIT |
               LC_INSTANCE_FLAG_ENFORCE_ANYHIT);
    flags |= opaque ? LC_INSTANCE_FLAG_DISABLE_ANYHIT :
                      LC_INSTANCE_FLAG_ENFORCE_ANYHIT;
    accel.instances[index].flags = flags;
}

__device__ void lc_accel_set_instance_user_id(LCAccel accel, lc_uint index, lc_uint user_id) noexcept {
    lc_assume(__isGlobal(accel.instances));
    accel.instances[index].user_id = user_id;
}

__device__ float atomicCAS(float *a, float cmp, float v) noexcept {
    return __uint_as_float(atomicCAS(reinterpret_cast<lc_uint *>(a),
                                     __float_as_uint(cmp),
                                     __float_as_uint(v)));
}

__device__ float atomicSub(float *a, float v) noexcept {
    return atomicAdd(a, -v);
}

__device__ float atomicMin(float *a, float v) noexcept {
    for (;;) {
        if (auto old = *a;// read old
            old <= v /* no need to update */ ||
            atomicCAS(a, old, v) == old) { return old; }
    }
}

__device__ float atomicMax(float *a, float v) noexcept {
    for (;;) {
        if (auto old = *a;// read old
            old >= v /* no need to update */ ||
            atomicCAS(a, old, v) == old) { return old; }
    }
}

#define lc_atomic_exchange(atomic_ref, value) atomicExch(&(atomic_ref), value)
#define lc_atomic_compare_exchange(atomic_ref, cmp, value) atomicCAS(&(atomic_ref), cmp, value)
#define lc_atomic_fetch_add(atomic_ref, value) atomicAdd(&(atomic_ref), value)
#define lc_atomic_fetch_sub(atomic_ref, value) atomicSub(&(atomic_ref), value)
#define lc_atomic_fetch_min(atomic_ref, value) atomicMin(&(atomic_ref), value)
#define lc_atomic_fetch_max(atomic_ref, value) atomicMax(&(atomic_ref), value)
#define lc_atomic_fetch_and(atomic_ref, value) atomicAnd(&(atomic_ref), value)
#define lc_atomic_fetch_or(atomic_ref, value) atomicOr(&(atomic_ref), value)
#define lc_atomic_fetch_xor(atomic_ref, value) atomicXor(&(atomic_ref), value)

// static block size
[[nodiscard]] __device__ constexpr lc_uint3 lc_block_size() noexcept {
    return LC_BLOCK_SIZE;
}

#ifdef LUISA_ENABLE_OPTIX

enum LCPayloadTypeID : lc_uint {
    LC_PAYLOAD_TYPE_DEFAULT = 0u,
    LC_PAYLOAD_TYPE_ID_0 = 1u << 0u,
    LC_PAYLOAD_TYPE_ID_1 = 1u << 1u,
    LC_PAYLOAD_TYPE_ID_2 = 1u << 2u,
    LC_PAYLOAD_TYPE_ID_3 = 1u << 3u,
    LC_PAYLOAD_TYPE_ID_4 = 1u << 4u,
    LC_PAYLOAD_TYPE_ID_5 = 1u << 5u,
    LC_PAYLOAD_TYPE_ID_6 = 1u << 6u,
    LC_PAYLOAD_TYPE_ID_7 = 1u << 7u,
};

#define LC_PAYLOAD_TYPE_RAY_TRACE (LC_PAYLOAD_TYPE_ID_0)
#define LC_PAYLOAD_TYPE_RAY_QUERY (LC_PAYLOAD_TYPE_ID_1)

void lc_set_payload_types(LCPayloadTypeID type) noexcept {
    asm volatile("call _optix_set_payload_types, (%0);"
                 :
                 : "r"(type));
}

template<lc_uint i>
void lc_set_payload(lc_uint x) noexcept {
    asm volatile("call _optix_set_payload, (%0, %1);"
                 :
                 : "r"(i), "r"(x)
                 :);
}

template<lc_uint i>
[[nodiscard]] auto lc_get_payload() noexcept {
    auto r = 0u;
    asm volatile("call (%0), _optix_get_payload, (%1);"
                 : "=r"(r)
                 : "r"(i)
                 :);
    return r;
}

[[nodiscard]] auto lc_get_primitive_index() noexcept {
    lc_uint u0;
    asm("call (%0), _optix_read_primitive_idx, ();"
        : "=r"(u0)
        :);
    return u0;
}

[[nodiscard]] auto lc_get_instance_index() noexcept {
    lc_uint u0;
    asm("call (%0), _optix_read_instance_idx, ();"
        : "=r"(u0)
        :);
    return u0;
}

[[nodiscard]] auto lc_get_bary_coords() noexcept {
    float f0, f1;
    asm("call (%0, %1), _optix_get_triangle_barycentrics, ();"
        : "=f"(f0), "=f"(f1)
        :);
    return lc_make_float2(f0, f1);
}

[[nodiscard]] auto lc_get_curve_parameter() noexcept {
    float f0;
    asm("call (%0), _optix_get_curve_parameter, ();"
        : "=f"(f0)
        :);
    return f0;
}

[[nodiscard]] auto lc_get_hit_distance() noexcept {
    float f0;
    asm("call (%0), _optix_get_ray_tmax, ();"
        : "=f"(f0)
        :);
    return f0;
}

[[nodiscard]] auto lc_get_ray_tmin() noexcept {
    float f0;
    asm("call (%0), _optix_get_ray_tmin, ();"
        : "=f"(f0)
        :);
    return f0;
}

[[nodiscard]] auto lc_get_ray_tmax() noexcept {
    float f0;
    asm("call (%0), _optix_get_ray_tmax, ();"
        : "=f"(f0)
        :);
    return f0;
}

[[nodiscard]] auto lc_undef() noexcept {
    auto u0 = 0u;
    asm("call (%0), _optix_undef_value, ();"
        : "=r"(u0)
        :);
    return u0;
}

void lc_shader_execution_reorder(lc_uint hint, lc_uint hint_bits) noexcept {
    asm volatile(
        "call (), _optix_hitobject_reorder, (%0,%1);"
        :
        : "r"(hint), "r"(hint_bits));
}

__device__ void lc_hit_object_reset() noexcept {
    asm volatile("call (), _optix_hitobject_make_nop, ();");
}

__device__ lc_float2 lc_hit_object_triangle_bary() noexcept {
    lc_uint u_bits, v_bits;
    asm volatile(
        "call (%0), _optix_hitobject_get_attribute, (%1);"
        : "=r"(u_bits)
        : "r"(0));
    asm volatile(
        "call (%0), _optix_hitobject_get_attribute, (%1);"
        : "=r"(v_bits)
        : "r"(1));
    return lc_make_float2(__int_as_float(u_bits), __int_as_float(v_bits));
}

__device__ lc_float lc_hit_object_curve_parameter() noexcept {
    lc_uint u_bits;
    asm volatile(
        "call (%0), _optix_hitobject_get_attribute, (%1);"
        : "=r"(u_bits)
        : "r"(0));
    return __int_as_float(u_bits);
}

__device__ bool lc_hit_object_is_hit() noexcept {
    lc_uint result;
    asm volatile(
        "call (%0), _optix_hitobject_is_hit, ();"
        : "=r"(result)
        :);
    return result;
}

__device__ lc_uint lc_hit_object_instance_index() noexcept {
    lc_uint result;
    asm volatile(
        "call (%0), _optix_hitobject_get_instance_idx, ();"
        : "=r"(result)
        :);
    return result;
}

__device__ lc_uint lc_hit_object_primitive_index() noexcept {
    lc_uint result;
    asm volatile(
        "call (%0), _optix_hitobject_get_primitive_idx, ();"
        : "=r"(result)
        :);
    return result;
}

__device__ lc_float lc_hit_object_ray_t_max() noexcept {
    float result;
    asm volatile(
        "call (%0), _optix_hitobject_get_ray_tmax, ();"
        : "=f"(result)
        :);
    return result;
}

__device__ lc_uint lc_hit_object_hit_kind() noexcept {
    lc_uint result;
    asm volatile(
        "call (%0), _optix_hitobject_get_hitkind, ();"
        : "=r"(result)
        :);
    return result;
}

enum LCRayFlags : lc_uint {
    LC_RAY_FLAG_NONE = 0u,
    LC_RAY_FLAG_DISABLE_ANYHIT = 1u << 0u,
    LC_RAY_FLAG_ENFORCE_ANYHIT = 1u << 1u,
    LC_RAY_FLAG_TERMINATE_ON_FIRST_HIT = 1u << 2u,
    LC_RAY_FLAG_DISABLE_CLOSESTHIT = 1u << 3u,
    LC_RAY_FLAG_CULL_BACK_FACING_TRIANGLES = 1u << 4u,
    LC_RAY_FLAG_CULL_FRONT_FACING_TRIANGLES = 1u << 5u,
    LC_RAY_FLAG_CULL_DISABLED_ANYHIT = 1u << 6u,
    LC_RAY_FLAG_CULL_ENFORCED_ANYHIT = 1u << 7u,
};

// ray query
enum LCHitKind : lc_uint {
    LC_HIT_KIND_NONE = 0x00u,
    LC_HIT_KIND_PROCEDURAL = 0x01u,
    LC_HIT_KIND_PROCEDURAL_TERMINATED = 0x02u,
    LC_HIT_KIND_TRIANGLE_FRONT_FACE = 0xfeu,
    LC_HIT_KIND_TRIANGLE_BACK_FACE = 0xffu,
};

#ifndef LUISA_RAY_QUERY_PAYLOAD_COUNT
#define LUISA_RAY_QUERY_PAYLOAD_COUNT 2u
#endif

template<lc_uint payload_type, lc_uint sbt_offset, lc_uint reg_count = 0u>
__device__ __forceinline__ void lc_ray_traverse_payload(
    lc_uint flags, LCAccel accel,
    LCRay ray, lc_float time, lc_uint mask,
    lc_uint (&p)[32]) noexcept {
    static_assert(reg_count <= 32u, "Register count must be less than or equal to 32.");
    auto ox = ray.m0[0];
    auto oy = ray.m0[1];
    auto oz = ray.m0[2];
    auto dx = ray.m2[0];
    auto dy = ray.m2[1];
    auto dz = ray.m2[2];
    auto t_min = ray.m1;
    auto t_max = ray.m3;
    auto u = lc_undef();
    lc_uint
        i0, i1, i2, i3, i4, i5, i6, i7,
        i8, i9, i10, i11, i12, i13, i14, i15,
        i16, i17, i18, i19, i20, i21, i22, i23,
        i24, i25, i26, i27, i28, i29, i30, i31;
    if constexpr (reg_count > 0u) { i0 = p[0u]; } else { i0 = u; }
    if constexpr (reg_count > 1u) { i1 = p[1u]; } else { i1 = u; }
    if constexpr (reg_count > 2u) { i2 = p[2u]; } else { i2 = u; }
    if constexpr (reg_count > 3u) { i3 = p[3u]; } else { i3 = u; }
    if constexpr (reg_count > 4u) { i4 = p[4u]; } else { i4 = u; }
    if constexpr (reg_count > 5u) { i5 = p[5u]; } else { i5 = u; }
    if constexpr (reg_count > 6u) { i6 = p[6u]; } else { i6 = u; }
    if constexpr (reg_count > 7u) { i7 = p[7u]; } else { i7 = u; }
    if constexpr (reg_count > 8u) { i8 = p[8u]; } else { i8 = u; }
    if constexpr (reg_count > 9u) { i9 = p[9u]; } else { i9 = u; }
    if constexpr (reg_count > 10u) { i10 = p[10u]; } else { i10 = u; }
    if constexpr (reg_count > 11u) { i11 = p[11u]; } else { i11 = u; }
    if constexpr (reg_count > 12u) { i12 = p[12u]; } else { i12 = u; }
    if constexpr (reg_count > 13u) { i13 = p[13u]; } else { i13 = u; }
    if constexpr (reg_count > 14u) { i14 = p[14u]; } else { i14 = u; }
    if constexpr (reg_count > 15u) { i15 = p[15u]; } else { i15 = u; }
    if constexpr (reg_count > 16u) { i16 = p[16u]; } else { i16 = u; }
    if constexpr (reg_count > 17u) { i17 = p[17u]; } else { i17 = u; }
    if constexpr (reg_count > 18u) { i18 = p[18u]; } else { i18 = u; }
    if constexpr (reg_count > 19u) { i19 = p[19u]; } else { i19 = u; }
    if constexpr (reg_count > 20u) { i20 = p[20u]; } else { i20 = u; }
    if constexpr (reg_count > 21u) { i21 = p[21u]; } else { i21 = u; }
    if constexpr (reg_count > 22u) { i22 = p[22u]; } else { i22 = u; }
    if constexpr (reg_count > 23u) { i23 = p[23u]; } else { i23 = u; }
    if constexpr (reg_count > 24u) { i24 = p[24u]; } else { i24 = u; }
    if constexpr (reg_count > 25u) { i25 = p[25u]; } else { i25 = u; }
    if constexpr (reg_count > 26u) { i26 = p[26u]; } else { i26 = u; }
    if constexpr (reg_count > 27u) { i27 = p[27u]; } else { i27 = u; }
    if constexpr (reg_count > 28u) { i28 = p[28u]; } else { i28 = u; }
    if constexpr (reg_count > 29u) { i29 = p[29u]; } else { i29 = u; }
    if constexpr (reg_count > 30u) { i30 = p[30u]; } else { i30 = u; }
    if constexpr (reg_count > 31u) { i31 = p[31u]; } else { i31 = u; }
    [[maybe_unused]] lc_uint
        o0, o1, o2, o3, o4, o5, o6, o7,
        o8, o9, o10, o11, o12, o13, o14, o15,
        o16, o17, o18, o19, o20, o21, o22, o23,
        o24, o25, o26, o27, o28, o29, o30, o31;
    // traverse without calling the closest or any hit programs
    asm volatile(
        "call"
        "(%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31),"
        "_optix_hitobject_traverse,"
        "(%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
        "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80);"
        : "=r"(o0), "=r"(o1), "=r"(o2), "=r"(o3), "=r"(o4), "=r"(o5), "=r"(o6), "=r"(o7), "=r"(o8),
          "=r"(o9), "=r"(o10), "=r"(o11), "=r"(o12), "=r"(o13), "=r"(o14), "=r"(o15), "=r"(o16),
          "=r"(o17), "=r"(o18), "=r"(o19), "=r"(o20), "=r"(o21), "=r"(o22), "=r"(o23), "=r"(o24),
          "=r"(o25), "=r"(o26), "=r"(o27), "=r"(o28), "=r"(o29), "=r"(o30), "=r"(o31)
        : "r"(payload_type), "l"(accel.handle), "f"(ox), "f"(oy), "f"(oz), "f"(dx), "f"(dy), "f"(dz), "f"(t_min),
          "f"(t_max), "f"(time), "r"(mask & 0xffu), "r"(flags), "r"(sbt_offset), "r"(0u),
          "r"(0u), "r"(reg_count),
          "r"(i0), "r"(i1), "r"(i2), "r"(i3), "r"(i4), "r"(i5), "r"(i6), "r"(i7),
          "r"(i8), "r"(i9), "r"(i10), "r"(i11), "r"(i12), "r"(i13), "r"(i14), "r"(i15),
          "r"(i16), "r"(i17), "r"(i18), "r"(i19), "r"(i20), "r"(i21), "r"(i22), "r"(i23),
          "r"(i24), "r"(i25), "r"(i26), "r"(i27), "r"(i28), "r"(i29), "r"(i30), "r"(i31));
    if constexpr (reg_count > 0u) { p[0u] = o0; }
    if constexpr (reg_count > 1u) { p[1u] = o1; }
    if constexpr (reg_count > 2u) { p[2u] = o2; }
    if constexpr (reg_count > 3u) { p[3u] = o3; }
    if constexpr (reg_count > 4u) { p[4u] = o4; }
    if constexpr (reg_count > 5u) { p[5u] = o5; }
    if constexpr (reg_count > 6u) { p[6u] = o6; }
    if constexpr (reg_count > 7u) { p[7u] = o7; }
    if constexpr (reg_count > 8u) { p[8u] = o8; }
    if constexpr (reg_count > 9u) { p[9u] = o9; }
    if constexpr (reg_count > 10u) { p[10u] = o10; }
    if constexpr (reg_count > 11u) { p[11u] = o11; }
    if constexpr (reg_count > 12u) { p[12u] = o12; }
    if constexpr (reg_count > 13u) { p[13u] = o13; }
    if constexpr (reg_count > 14u) { p[14u] = o14; }
    if constexpr (reg_count > 15u) { p[15u] = o15; }
    if constexpr (reg_count > 16u) { p[16u] = o16; }
    if constexpr (reg_count > 17u) { p[17u] = o17; }
    if constexpr (reg_count > 18u) { p[18u] = o18; }
    if constexpr (reg_count > 19u) { p[19u] = o19; }
    if constexpr (reg_count > 20u) { p[20u] = o20; }
    if constexpr (reg_count > 21u) { p[21u] = o21; }
    if constexpr (reg_count > 22u) { p[22u] = o22; }
    if constexpr (reg_count > 23u) { p[23u] = o23; }
    if constexpr (reg_count > 24u) { p[24u] = o24; }
    if constexpr (reg_count > 25u) { p[25u] = o25; }
    if constexpr (reg_count > 26u) { p[26u] = o26; }
    if constexpr (reg_count > 27u) { p[27u] = o27; }
    if constexpr (reg_count > 28u) { p[28u] = o28; }
    if constexpr (reg_count > 29u) { p[29u] = o29; }
    if constexpr (reg_count > 30u) { p[30u] = o30; }
    if constexpr (reg_count > 31u) { p[31u] = o31; }
}

template<lc_uint payload_type, lc_uint sbt_offset, lc_uint reg_count = 0u>
void lc_ray_traverse(lc_uint flags, LCAccel accel,
                     LCRay ray, lc_float time, lc_uint mask,
                     lc_uint r0 = lc_undef(),
                     lc_uint r1 = lc_undef()) noexcept {
    static_assert(reg_count <= 2u, "Register count must be less than or equal to 2.");
    lc_uint p[32]{};
    if constexpr (reg_count > 0u) { p[0u] = r0; }
    if constexpr (reg_count > 1u) { p[1u] = r1; }
    lc_ray_traverse_payload<payload_type, sbt_offset, reg_count>(
        flags, accel, ray, time, mask, p);
}

template<lc_uint flags>
[[nodiscard]] auto lc_accel_trace_closest_impl(LCAccel accel, LCRay ray, lc_float time, lc_uint mask) noexcept {
    // traverse
    lc_ray_traverse<LC_PAYLOAD_TYPE_RAY_TRACE, 0u>(flags, accel, ray, time, mask);
    // decode the hit
    auto hit = [] {
        auto inst = lc_hit_object_instance_index();
        auto prim = lc_hit_object_primitive_index();
#ifdef LUISA_ENABLE_OPTIX_CURVE
        auto hit_kind = lc_hit_object_hit_kind();
        auto bary = hit_kind == LC_HIT_KIND_TRIANGLE_FRONT_FACE ||
                            hit_kind == LC_HIT_KIND_TRIANGLE_BACK_FACE ?
                        lc_hit_object_triangle_bary() :
                        lc_make_float2(lc_hit_object_curve_parameter(), -1.f);
#else
        auto bary = lc_hit_object_triangle_bary();
#endif
        auto t = lc_hit_object_ray_t_max();
        return LCTriangleHit{inst, prim, bary, t};
    }();
    hit.m0 = lc_hit_object_is_hit() ? hit.m0 : ~0u;
    lc_hit_object_reset();
    return hit;
}

template<lc_uint flags>
[[nodiscard]] auto lc_accel_trace_any_impl(LCAccel accel, LCRay ray, lc_float time, lc_uint mask) noexcept {
    // traverse
    lc_ray_traverse<LC_PAYLOAD_TYPE_RAY_TRACE, 0u>(flags, accel, ray, time, mask);
    // decode if hit
    auto is_hit = lc_hit_object_is_hit();
    lc_hit_object_reset();
    return is_hit;
}

[[nodiscard]] auto lc_accel_trace_closest(LCAccel accel, LCRay ray, lc_uint mask) noexcept {
    constexpr auto flags = LC_RAY_FLAG_DISABLE_ANYHIT |
                           LC_RAY_FLAG_DISABLE_CLOSESTHIT;
    return lc_accel_trace_closest_impl<flags>(accel, ray, 0.f, mask);
}

[[nodiscard]] auto lc_accel_trace_any(LCAccel accel, LCRay ray, lc_uint mask) noexcept {
    constexpr auto flags = LC_RAY_FLAG_DISABLE_ANYHIT |
                           LC_RAY_FLAG_TERMINATE_ON_FIRST_HIT |
                           LC_RAY_FLAG_DISABLE_CLOSESTHIT;
    return lc_accel_trace_any_impl<flags>(accel, ray, 0.f, mask);
}

[[nodiscard]] auto lc_accel_trace_closest_motion_blur(LCAccel accel, LCRay ray, lc_float time, lc_uint mask) noexcept {
    constexpr auto flags = LC_RAY_FLAG_DISABLE_ANYHIT |
                           LC_RAY_FLAG_DISABLE_CLOSESTHIT;
    return lc_accel_trace_closest_impl<flags>(accel, ray, time, mask);
}

[[nodiscard]] auto lc_accel_trace_any_motion_blur(LCAccel accel, LCRay ray, lc_float time, lc_uint mask) noexcept {
    constexpr auto flags = LC_RAY_FLAG_DISABLE_ANYHIT |
                           LC_RAY_FLAG_TERMINATE_ON_FIRST_HIT |
                           LC_RAY_FLAG_DISABLE_CLOSESTHIT;
    return lc_accel_trace_any_impl<flags>(accel, ray, time, mask);
}

[[nodiscard]] auto lc_dispatch_id() noexcept {
    lc_uint u0, u1, u2;
    asm("call (%0), _optix_get_launch_index_x, ();"
        : "=r"(u0)
        :);
    asm("call (%0), _optix_get_launch_index_y, ();"
        : "=r"(u1)
        :);
    asm("call (%0), _optix_get_launch_index_z, ();"
        : "=r"(u2)
        :);
    return lc_make_uint3(u0, u1, u2);
}

[[nodiscard]] auto lc_dispatch_size() noexcept {
    lc_uint u0, u1, u2;
    asm("call (%0), _optix_get_launch_dimension_x, ();"
        : "=r"(u0)
        :);
    asm("call (%0), _optix_get_launch_dimension_y, ();"
        : "=r"(u1)
        :);
    asm("call (%0), _optix_get_launch_dimension_z, ();"
        : "=r"(u2)
        :);
    return lc_make_uint3(u0, u1, u2);
}

#define lc_kernel_id() static_cast<lc_uint>(params.ls_kid.w)

[[nodiscard]] auto lc_thread_id() noexcept {
    return lc_dispatch_id() % lc_block_size();
}

[[nodiscard]] auto lc_block_id() noexcept {
    return lc_dispatch_id() / lc_block_size();
}

[[nodiscard]] auto lc_get_hit_kind() noexcept {
    auto u0 = 0u;
    asm("call (%0), _optix_get_hit_kind, ();"
        : "=r"(u0)
        :);
    return u0;
}

enum LCHitTypePrefix : lc_uint {
    LC_HIT_TYPE_PREFIX_TRIANGLE = 0x0u << 28u,
    LC_HIT_TYPE_PREFIX_PROCEDURAL = 0x1u << 28u,
    LC_HIT_TYPE_PREFIX_MASK = 0xfu << 28u,
};

struct LCIntersectionResult {
    lc_float t_hit{};
    lc_bool committed{};
    lc_bool terminated{};
};

struct LCRayQuery {
    LCAccel accel;
    LCRay ray;
    lc_float time;
    lc_uint mask;
    lc_uint flags;
    LCCommittedHit hit;
    LCIntersectionResult result{};
};

using LCRayQueryAll = LCRayQuery;
using LCRayQueryAny = LCRayQuery;

[[nodiscard]] auto lc_ray_query_decode_hit() noexcept {
    auto hit = [] {// found closest hit
        auto inst = lc_hit_object_instance_index();
        auto prim = lc_hit_object_primitive_index();
        auto hit_kind = lc_hit_object_hit_kind();
        auto kind = hit_kind > 127u ?
                        static_cast<lc_uint>(LCHitType::BUILTIN) :
                        static_cast<lc_uint>(LCHitType::PROCEDURAL);
#ifdef LUISA_ENABLE_OPTIX_CURVE
        auto bary = kind == static_cast<lc_uint>(LCHitType::BUILTIN) ?
                        (hit_kind == LC_HIT_KIND_TRIANGLE_FRONT_FACE ||
                                 hit_kind == LC_HIT_KIND_TRIANGLE_BACK_FACE ?
                             lc_hit_object_triangle_bary() :
                             lc_make_float2(lc_hit_object_curve_parameter(), -1.f)) :
                        lc_make_float2(0.f, 0.f);
#else
        auto bary = kind == static_cast<lc_uint>(LCHitType::BUILTIN) ?
                        lc_hit_object_triangle_bary() :
                        lc_make_float2(0.f, 0.f);
#endif
        auto dist = lc_hit_object_ray_t_max();
        return LCCommittedHit{inst, prim, bary, kind, dist};
    }();
    auto is_hit = lc_hit_object_is_hit();
    lc_hit_object_reset();
    hit.m0 = is_hit ? hit.m0 : ~0u;
    hit.m3 = is_hit ? hit.m3 : static_cast<lc_uint>(LCHitType::MISS);
    return hit;
}

void lc_ray_query_trace(LCRayQuery &q, lc_uint impl_tag, void *ctx) noexcept {
    auto p_ctx = reinterpret_cast<lc_ulong>(ctx);
    lc_uint payload[32]{};
    payload[0u] = (impl_tag << 24u) | (static_cast<lc_uint>(p_ctx >> 32u) & 0xffffffu);
    payload[1u] = static_cast<lc_uint>(p_ctx);
    // traverse
    lc_ray_traverse_payload<LC_PAYLOAD_TYPE_RAY_QUERY, 5u, LUISA_RAY_QUERY_PAYLOAD_COUNT>(
        q.flags, q.accel, q.ray, q.time, q.mask, payload);
    q.hit = lc_ray_query_decode_hit();
}

void lc_ray_query_trace_direct(LCRayQuery &q, lc_uint (&payload)[32]) noexcept {
    lc_ray_traverse_payload<LC_PAYLOAD_TYPE_RAY_QUERY, 5u, LUISA_RAY_QUERY_PAYLOAD_COUNT>(
        q.flags, q.accel, q.ray, q.time, q.mask, payload);
    q.hit = lc_ray_query_decode_hit();
}

[[nodiscard]] auto lc_accel_query_all(LCAccel accel, LCRay ray, lc_uint mask) noexcept {
    constexpr auto flags = LC_RAY_FLAG_DISABLE_CLOSESTHIT;
    return LCRayQueryAll{accel, ray, 0.f, mask, flags, LCCommittedHit{}};
}

[[nodiscard]] auto lc_accel_query_any(LCAccel accel, LCRay ray, lc_uint mask) noexcept {
    constexpr auto flags = LC_RAY_FLAG_TERMINATE_ON_FIRST_HIT |
                           LC_RAY_FLAG_DISABLE_CLOSESTHIT;
    return LCRayQueryAny{accel, ray, 0.f, mask, flags, LCCommittedHit{}};
}

[[nodiscard]] auto lc_accel_query_all_motion_blur(LCAccel accel, LCRay ray, lc_float time, lc_uint mask) noexcept {
    constexpr auto flags = LC_RAY_FLAG_DISABLE_CLOSESTHIT;
    return LCRayQueryAll{accel, ray, time, mask, flags, LCCommittedHit{}};
}

[[nodiscard]] auto lc_accel_query_any_motion_blur(LCAccel accel, LCRay ray, lc_float time, lc_uint mask) noexcept {
    constexpr auto flags = LC_RAY_FLAG_TERMINATE_ON_FIRST_HIT |
                           LC_RAY_FLAG_DISABLE_CLOSESTHIT;
    return LCRayQueryAny{accel, ray, time, mask, flags, LCCommittedHit{}};
}

[[nodiscard]] auto lc_ray_query_committed_hit(LCRayQuery q) noexcept {
    return q.hit;
}

[[nodiscard]] auto lc_ray_query_triangle_candidate() noexcept {
    auto inst = lc_get_instance_index();
    auto prim = lc_get_primitive_index();
#ifdef LUISA_ENABLE_OPTIX_CURVE
    auto kind = lc_get_hit_kind();
    auto bary = kind == LC_HIT_KIND_TRIANGLE_FRONT_FACE ||
                        kind == LC_HIT_KIND_TRIANGLE_BACK_FACE ?
                    lc_get_bary_coords() :
                    lc_make_float2(lc_get_curve_parameter(), -1.f);
#else
    auto bary = lc_get_bary_coords();
#endif
    auto t_hit = lc_get_hit_distance();
    return LCTriangleHit{inst, prim, bary, t_hit};
}

[[nodiscard]] auto lc_ray_query_procedural_candidate() noexcept {
    auto inst = lc_get_instance_index();
    auto prim = lc_get_primitive_index();
    return LCProceduralHit{inst, prim};
}

[[nodiscard]] auto lc_ray_query_world_ray(const LCRayQuery &q) noexcept {
    float ox, oy, oz, t_min, dx, dy, dz;
    // origin
    asm("call (%0), _optix_get_world_ray_origin_x, ();"
        : "=f"(ox)
        :);
    asm("call (%0), _optix_get_world_ray_origin_y, ();"
        : "=f"(oy)
        :);
    asm("call (%0), _optix_get_world_ray_origin_z, ();"
        : "=f"(oz)
        :);
    // t_min
    asm("call (%0), _optix_get_ray_tmin, ();"
        : "=f"(t_min)
        :);
    // direction
    asm("call (%0), _optix_get_world_ray_direction_x, ();"
        : "=f"(dx)
        :);
    asm("call (%0), _optix_get_world_ray_direction_y, ();"
        : "=f"(dy)
        :);
    asm("call (%0), _optix_get_world_ray_direction_z, ();"
        : "=f"(dz)
        :);
    LCRay ray{};
    ray.m0[0] = ox;
    ray.m0[1] = oy;
    ray.m0[2] = oz;
    ray.m1 = t_min;
    ray.m2[0] = dx;
    ray.m2[1] = dy;
    ray.m2[2] = dz;
    ray.m3 = q.ray.m3;
    return ray;
}

[[nodiscard]] auto lc_ray_query_object_ray(const LCRayQuery &q) noexcept {
    float ox, oy, oz, t_min, dx, dy, dz;
    asm("call (%0), _optix_get_object_ray_origin_x, ();" : "=f"(ox) :);
    asm("call (%0), _optix_get_object_ray_origin_y, ();" : "=f"(oy) :);
    asm("call (%0), _optix_get_object_ray_origin_z, ();" : "=f"(oz) :);
    asm("call (%0), _optix_get_ray_tmin, ();" : "=f"(t_min) :);
    asm("call (%0), _optix_get_object_ray_direction_x, ();" : "=f"(dx) :);
    asm("call (%0), _optix_get_object_ray_direction_y, ();" : "=f"(dy) :);
    asm("call (%0), _optix_get_object_ray_direction_z, ();" : "=f"(dz) :);
    LCRay ray{};
    ray.m0[0] = ox;
    ray.m0[1] = oy;
    ray.m0[2] = oz;
    ray.m1 = t_min;
    ray.m2[0] = dx;
    ray.m2[1] = dy;
    ray.m2[2] = dz;
    ray.m3 = q.ray.m3;
    return ray;
}

void lc_ray_query_report_intersection(lc_uint kind, lc_float t) noexcept {
    auto ret = 0u;
    asm volatile("call (%0), _optix_report_intersection_0"
                 ", (%1, %2);"
                 : "=r"(ret)
                 : "f"(t), "r"(kind)
                 :);
}

void lc_ray_query_ignore_intersection() noexcept {
    asm volatile("call _optix_ignore_intersection, ();");
}

void lc_ray_query_terminate() noexcept {
    asm volatile("call _optix_terminate_ray, ();");
}

#if LUISA_RAY_QUERY_IMPL_COUNT > 32
#error "LUISA_RAY_QUERY_IMPL_COUNT must be less than or equal to 32"
#endif

#define LUISA_DECL_RAY_QUERY_PROCEDURAL_IMPL(index) \
    [[nodiscard]] __device__ __forceinline__ LCIntersectionResult lc_ray_query_procedural_intersection_##index(void *ctx_in) noexcept

#define LUISA_DECL_RAY_QUERY_TRIANGLE_IMPL(index) \
    [[nodiscard]] __device__ __forceinline__ LCIntersectionResult lc_ray_query_triangle_intersection_##index(void *ctx_in) noexcept

#define LC_RAY_QUERY_PROCEDURAL_CANDIDATE_HIT(q) lc_ray_query_procedural_candidate()
#define LC_RAY_QUERY_TRIANGLE_CANDIDATE_HIT(q) lc_ray_query_triangle_candidate()
#define LC_RAY_QUERY_WORLD_RAY(q) lc_ray_query_world_ray(q)
#define LC_RAY_QUERY_OBJECT_RAY(q) lc_ray_query_object_ray(q)
#define LC_RAY_QUERY_COMMIT_TRIANGLE(q)     \
    do {                                    \
        (q).result.committed = true;        \
        (q).ray.m3 = lc_get_hit_distance(); \
    } while (false)
#define LC_RAY_QUERY_COMMIT_PROCEDURAL(q, t)              \
    do {                                                  \
        auto _lc_t = static_cast<lc_float>(t);            \
        if (_lc_t >= (q).ray.m1 && _lc_t <= (q).ray.m3) { \
            (q).result.committed = true;                  \
            (q).result.t_hit = _lc_t;                     \
            (q).ray.m3 = _lc_t;                           \
        }                                                 \
    } while (false)
#define LC_RAY_QUERY_TERMINATE(q) static_cast<void>((q).result.terminated = true)

// declare `lc_ray_query_intersection` for at most 32 implementations
LUISA_DECL_RAY_QUERY_PROCEDURAL_IMPL(0);
LUISA_DECL_RAY_QUERY_PROCEDURAL_IMPL(1);
LUISA_DECL_RAY_QUERY_PROCEDURAL_IMPL(2);
LUISA_DECL_RAY_QUERY_PROCEDURAL_IMPL(3);
LUISA_DECL_RAY_QUERY_PROCEDURAL_IMPL(4);
LUISA_DECL_RAY_QUERY_PROCEDURAL_IMPL(5);
LUISA_DECL_RAY_QUERY_PROCEDURAL_IMPL(6);
LUISA_DECL_RAY_QUERY_PROCEDURAL_IMPL(7);
LUISA_DECL_RAY_QUERY_PROCEDURAL_IMPL(8);
LUISA_DECL_RAY_QUERY_PROCEDURAL_IMPL(9);
LUISA_DECL_RAY_QUERY_PROCEDURAL_IMPL(10);
LUISA_DECL_RAY_QUERY_PROCEDURAL_IMPL(11);
LUISA_DECL_RAY_QUERY_PROCEDURAL_IMPL(12);
LUISA_DECL_RAY_QUERY_PROCEDURAL_IMPL(13);
LUISA_DECL_RAY_QUERY_PROCEDURAL_IMPL(14);
LUISA_DECL_RAY_QUERY_PROCEDURAL_IMPL(15);
LUISA_DECL_RAY_QUERY_PROCEDURAL_IMPL(16);
LUISA_DECL_RAY_QUERY_PROCEDURAL_IMPL(17);
LUISA_DECL_RAY_QUERY_PROCEDURAL_IMPL(18);
LUISA_DECL_RAY_QUERY_PROCEDURAL_IMPL(19);
LUISA_DECL_RAY_QUERY_PROCEDURAL_IMPL(20);
LUISA_DECL_RAY_QUERY_PROCEDURAL_IMPL(21);
LUISA_DECL_RAY_QUERY_PROCEDURAL_IMPL(22);
LUISA_DECL_RAY_QUERY_PROCEDURAL_IMPL(23);
LUISA_DECL_RAY_QUERY_PROCEDURAL_IMPL(24);
LUISA_DECL_RAY_QUERY_PROCEDURAL_IMPL(25);
LUISA_DECL_RAY_QUERY_PROCEDURAL_IMPL(26);
LUISA_DECL_RAY_QUERY_PROCEDURAL_IMPL(27);
LUISA_DECL_RAY_QUERY_PROCEDURAL_IMPL(28);
LUISA_DECL_RAY_QUERY_PROCEDURAL_IMPL(29);
LUISA_DECL_RAY_QUERY_PROCEDURAL_IMPL(30);
LUISA_DECL_RAY_QUERY_PROCEDURAL_IMPL(31);

LUISA_DECL_RAY_QUERY_TRIANGLE_IMPL(0);
LUISA_DECL_RAY_QUERY_TRIANGLE_IMPL(1);
LUISA_DECL_RAY_QUERY_TRIANGLE_IMPL(2);
LUISA_DECL_RAY_QUERY_TRIANGLE_IMPL(3);
LUISA_DECL_RAY_QUERY_TRIANGLE_IMPL(4);
LUISA_DECL_RAY_QUERY_TRIANGLE_IMPL(5);
LUISA_DECL_RAY_QUERY_TRIANGLE_IMPL(6);
LUISA_DECL_RAY_QUERY_TRIANGLE_IMPL(7);
LUISA_DECL_RAY_QUERY_TRIANGLE_IMPL(8);
LUISA_DECL_RAY_QUERY_TRIANGLE_IMPL(9);
LUISA_DECL_RAY_QUERY_TRIANGLE_IMPL(10);
LUISA_DECL_RAY_QUERY_TRIANGLE_IMPL(11);
LUISA_DECL_RAY_QUERY_TRIANGLE_IMPL(12);
LUISA_DECL_RAY_QUERY_TRIANGLE_IMPL(13);
LUISA_DECL_RAY_QUERY_TRIANGLE_IMPL(14);
LUISA_DECL_RAY_QUERY_TRIANGLE_IMPL(15);
LUISA_DECL_RAY_QUERY_TRIANGLE_IMPL(16);
LUISA_DECL_RAY_QUERY_TRIANGLE_IMPL(17);
LUISA_DECL_RAY_QUERY_TRIANGLE_IMPL(18);
LUISA_DECL_RAY_QUERY_TRIANGLE_IMPL(19);
LUISA_DECL_RAY_QUERY_TRIANGLE_IMPL(20);
LUISA_DECL_RAY_QUERY_TRIANGLE_IMPL(21);
LUISA_DECL_RAY_QUERY_TRIANGLE_IMPL(22);
LUISA_DECL_RAY_QUERY_TRIANGLE_IMPL(23);
LUISA_DECL_RAY_QUERY_TRIANGLE_IMPL(24);
LUISA_DECL_RAY_QUERY_TRIANGLE_IMPL(25);
LUISA_DECL_RAY_QUERY_TRIANGLE_IMPL(26);
LUISA_DECL_RAY_QUERY_TRIANGLE_IMPL(27);
LUISA_DECL_RAY_QUERY_TRIANGLE_IMPL(28);
LUISA_DECL_RAY_QUERY_TRIANGLE_IMPL(29);
LUISA_DECL_RAY_QUERY_TRIANGLE_IMPL(30);
LUISA_DECL_RAY_QUERY_TRIANGLE_IMPL(31);

#ifdef LUISA_ENABLE_OPTIX_RAY_QUERY

#ifdef LUISA_ENABLE_OPTIX_RAY_QUERY_PROCEDURAL
extern "C" __global__ void __intersection__ray_query() {
#if LUISA_RAY_QUERY_IMPL_COUNT > 0
    lc_set_payload_types(LC_PAYLOAD_TYPE_RAY_QUERY);
#if LUISA_RAY_QUERY_IMPL_COUNT == 1 && defined(LUISA_RAY_QUERY_ALL_DIRECT_PAYLOAD)
    auto r = lc_ray_query_procedural_intersection_0(nullptr);
#else
    auto query_id_and_p_ctx_hi = lc_get_payload<0u>();
    auto query_id = static_cast<lc_uint>(query_id_and_p_ctx_hi >> 24u);
#ifdef LUISA_RAY_QUERY_ALL_DIRECT_PAYLOAD
    void *ctx = nullptr;
#else
    auto p_ctx_hi = static_cast<lc_uint>(query_id_and_p_ctx_hi & 0xffffffu);
    auto p_ctx_lo = lc_get_payload<1u>();
    auto ctx = reinterpret_cast<void *>((static_cast<lc_ulong>(p_ctx_hi) << 32u) | p_ctx_lo);
#endif
    LCIntersectionResult r{};
    switch (query_id) {
#if LUISA_RAY_QUERY_IMPL_COUNT > 0
        case 0u: r = lc_ray_query_procedural_intersection_0(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 1
        case 1u: r = lc_ray_query_procedural_intersection_1(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 2
        case 2u: r = lc_ray_query_procedural_intersection_2(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 3
        case 3u: r = lc_ray_query_procedural_intersection_3(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 4
        case 4u: r = lc_ray_query_procedural_intersection_4(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 5
        case 5u: r = lc_ray_query_procedural_intersection_5(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 6
        case 6u: r = lc_ray_query_procedural_intersection_6(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 7
        case 7u: r = lc_ray_query_procedural_intersection_7(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 8
        case 8u: r = lc_ray_query_procedural_intersection_8(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 9
        case 9u: r = lc_ray_query_procedural_intersection_9(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 10
        case 10u: r = lc_ray_query_procedural_intersection_10(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 11
        case 11u: r = lc_ray_query_procedural_intersection_11(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 12
        case 12u: r = lc_ray_query_procedural_intersection_12(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 13
        case 13u: r = lc_ray_query_procedural_intersection_13(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 14
        case 14u: r = lc_ray_query_procedural_intersection_14(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 15
        case 15u: r = lc_ray_query_procedural_intersection_15(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 16
        case 16u: r = lc_ray_query_procedural_intersection_16(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 17
        case 17u: r = lc_ray_query_procedural_intersection_17(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 18
        case 18u: r = lc_ray_query_procedural_intersection_18(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 19
        case 19u: r = lc_ray_query_procedural_intersection_19(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 20
        case 20u: r = lc_ray_query_procedural_intersection_20(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 21
        case 21u: r = lc_ray_query_procedural_intersection_21(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 22
        case 22u: r = lc_ray_query_procedural_intersection_22(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 23
        case 23u: r = lc_ray_query_procedural_intersection_23(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 24
        case 24u: r = lc_ray_query_procedural_intersection_24(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 25
        case 25u: r = lc_ray_query_procedural_intersection_25(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 26
        case 26u: r = lc_ray_query_procedural_intersection_26(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 27
        case 27u: r = lc_ray_query_procedural_intersection_27(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 28
        case 28u: r = lc_ray_query_procedural_intersection_28(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 29
        case 29u: r = lc_ray_query_procedural_intersection_29(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 30
        case 30u: r = lc_ray_query_procedural_intersection_30(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 31
        case 31u: r = lc_ray_query_procedural_intersection_31(ctx); break;
#endif
        default: lc_unreachable(__FILE__, __LINE__);
    }
#endif
    if (r.committed) {
        lc_ray_query_report_intersection(
            r.terminated ?
                LC_HIT_KIND_PROCEDURAL_TERMINATED :
                LC_HIT_KIND_PROCEDURAL,
            r.t_hit);
    }
#endif
}
#endif

extern "C" __global__ void __anyhit__ray_query() {
#if LUISA_RAY_QUERY_IMPL_COUNT > 0
    lc_set_payload_types(LC_PAYLOAD_TYPE_RAY_QUERY);
    auto should_terminate = false;
#ifdef LUISA_ENABLE_OPTIX_RAY_QUERY_PROCEDURAL
    auto hit_kind = lc_get_hit_kind();
    if (hit_kind > 127u) {// triangle
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT == 1 && defined(LUISA_RAY_QUERY_ALL_DIRECT_PAYLOAD)
        auto r = lc_ray_query_triangle_intersection_0(nullptr);
#else
        auto query_id_and_p_ctx_hi = lc_get_payload<0u>();
        auto query_id = static_cast<lc_uint>(query_id_and_p_ctx_hi >> 24u);
#ifdef LUISA_RAY_QUERY_ALL_DIRECT_PAYLOAD
        void *ctx = nullptr;
#else
        auto p_ctx_hi = static_cast<lc_uint>(query_id_and_p_ctx_hi & 0xffffffu);
        auto p_ctx_lo = lc_get_payload<1u>();
        auto ctx = reinterpret_cast<void *>((static_cast<lc_ulong>(p_ctx_hi) << 32u) | p_ctx_lo);
#endif
        LCIntersectionResult r{};
        switch (query_id) {
#if LUISA_RAY_QUERY_IMPL_COUNT > 0
            case 0u: r = lc_ray_query_triangle_intersection_0(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 1
            case 1u: r = lc_ray_query_triangle_intersection_1(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 2
            case 2u: r = lc_ray_query_triangle_intersection_2(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 3
            case 3u: r = lc_ray_query_triangle_intersection_3(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 4
            case 4u: r = lc_ray_query_triangle_intersection_4(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 5
            case 5u: r = lc_ray_query_triangle_intersection_5(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 6
            case 6u: r = lc_ray_query_triangle_intersection_6(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 7
            case 7u: r = lc_ray_query_triangle_intersection_7(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 8
            case 8u: r = lc_ray_query_triangle_intersection_8(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 9
            case 9u: r = lc_ray_query_triangle_intersection_9(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 10
            case 10u: r = lc_ray_query_triangle_intersection_10(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 11
            case 11u: r = lc_ray_query_triangle_intersection_11(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 12
            case 12u: r = lc_ray_query_triangle_intersection_12(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 13
            case 13u: r = lc_ray_query_triangle_intersection_13(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 14
            case 14u: r = lc_ray_query_triangle_intersection_14(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 15
            case 15u: r = lc_ray_query_triangle_intersection_15(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 16
            case 16u: r = lc_ray_query_triangle_intersection_16(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 17
            case 17u: r = lc_ray_query_triangle_intersection_17(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 18
            case 18u: r = lc_ray_query_triangle_intersection_18(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 19
            case 19u: r = lc_ray_query_triangle_intersection_19(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 20
            case 20u: r = lc_ray_query_triangle_intersection_20(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 21
            case 21u: r = lc_ray_query_triangle_intersection_21(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 22
            case 22u: r = lc_ray_query_triangle_intersection_22(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 23
            case 23u: r = lc_ray_query_triangle_intersection_23(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 24
            case 24u: r = lc_ray_query_triangle_intersection_24(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 25
            case 25u: r = lc_ray_query_triangle_intersection_25(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 26
            case 26u: r = lc_ray_query_triangle_intersection_26(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 27
            case 27u: r = lc_ray_query_triangle_intersection_27(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 28
            case 28u: r = lc_ray_query_triangle_intersection_28(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 29
            case 29u: r = lc_ray_query_triangle_intersection_29(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 30
            case 30u: r = lc_ray_query_triangle_intersection_30(ctx); break;
#endif
#if LUISA_RAY_QUERY_IMPL_COUNT > 31
            case 31u: r = lc_ray_query_triangle_intersection_31(ctx); break;
#endif
            default: lc_unreachable(__FILE__, __LINE__);
        }
#endif
        // ignore the intersection if not committed
        if (!r.committed) { lc_ray_query_ignore_intersection(); }
        should_terminate = r.terminated;
#ifdef LUISA_ENABLE_OPTIX_RAY_QUERY_PROCEDURAL
    } else {// procedural
        should_terminate = hit_kind == LC_HIT_KIND_PROCEDURAL_TERMINATED;
    }
#endif
    if (should_terminate) {
        lc_ray_query_terminate();
    }
#endif
}

#endif

#else

#define lc_dispatch_size() lc_make_uint3(params.ls_kid)
#define lc_kernel_id() static_cast<lc_uint>(params.ls_kid.w)

void lc_shader_execution_reorder(lc_uint hint, lc_uint hint_bits) noexcept {
    // do nothing since SER is not supported in plain CUDA
}

[[nodiscard]] __device__ auto lc_thread_id() noexcept {
    return lc_make_uint3(lc_uint(threadIdx.x),
                         lc_uint(threadIdx.y),
                         lc_uint(threadIdx.z));
}

[[nodiscard]] __device__ auto lc_block_id() noexcept {
    return lc_make_uint3(lc_uint(blockIdx.x),
                         lc_uint(blockIdx.y),
                         lc_uint(blockIdx.z));
}

[[nodiscard]] __device__ auto lc_dispatch_id() noexcept {
    return lc_block_id() * lc_block_size() + lc_thread_id();
}

__device__ void lc_synchronize_block() noexcept {
    __syncthreads();
}

// === Cluster Launch Control (CUDA Blackwell SM 10.0+) ===

// The DSL passes Shared<T> objects as lc_array<T, N> references; the barrier
// address is the shared address of element 0.
template<size_t N>
__device__ inline void lc_mbarrier_init(lc_array<lc_ulong, N> &bar, lc_uint count) noexcept {
    auto *p = &bar[0];
    asm volatile("mbarrier.init.shared.b64 [%0], %1;"
                 :: "r"((unsigned)__cvta_generic_to_shared(p)), "r"(count)
                 : "memory");
}

// Arrive on mbarrier with expected transaction count
template<size_t N>
__device__ inline void lc_mbarrier_arrive_expect_tx(
    lc_array<lc_ulong, N> &bar, lc_uint tx_bytes) noexcept {
    auto *p = &bar[0];
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;"
                 :: "r"((unsigned)__cvta_generic_to_shared(p)), "r"(tx_bytes)
                 : "memory");
}

// Try-wait on mbarrier with parity
template<size_t N>
__device__ inline bool lc_mbarrier_try_wait_parity(
    lc_array<lc_ulong, N> &bar, lc_uint phase) noexcept {
    auto *p = &bar[0];
    lc_uint result;
    asm volatile(
        "{\n\t"
        ".reg .pred P_OUT;\n\t"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P_OUT, [%1], %2;\n\t"
        "selp.b32 %0, 1, 0, P_OUT;\n\t"
        "}"
        : "=r"(result)
        : "r"((unsigned)__cvta_generic_to_shared(p)), "r"(phase)
        : "memory");
    return result != 0;
}

// Proxy fence acquire (before cancellation)
__device__ inline void lc_fence_proxy_async_acquire() noexcept {
    // ptxas rejects the non-canonical fence.proxy.async.acquire/release
    // modifiers; the plain fence.proxy.async is the canonical form (the only
    // async-proxy fence) and is what CUTLASS emits on both sides.
    asm volatile("fence.proxy.async;" ::: "memory");
}

// Proxy fence release (after reading result)
__device__ inline void lc_fence_proxy_async_release() noexcept {
    asm volatile("fence.proxy.async;" ::: "memory");
}

// === Extended mbarrier / proxy-fence / cluster-barrier (CUTLASS CLC pipeline support, PTX ISA 8.6) ===

// Arrive on mbarrier with count (cluster-scope release semantics)
template<size_t N>
__device__ inline void lc_mbarrier_arrive(lc_array<lc_ulong, N> &bar, lc_uint count) noexcept {
    auto *p = &bar[0];
    asm volatile("mbarrier.arrive.release.cluster.shared::cta.b64 _, [%0], %1;"
                 :: "r"((unsigned)__cvta_generic_to_shared(p)), "r"(count)
                 : "memory");
}

// Arrive-drop on mbarrier without completing the phase (state kept in a register)
template<size_t N>
__device__ inline void lc_mbarrier_arrive_no_complete(lc_array<lc_ulong, N> &bar, lc_uint count) noexcept {
    auto *p = &bar[0];
    lc_ulong state;
    asm volatile("mbarrier.arrive.noComplete.shared.b64 %0, [%1], %2;"
                 : "=l"(state)
                 : "r"((unsigned)__cvta_generic_to_shared(p)), "r"(count)
                 : "memory");
}

// Set the expected transaction count of an mbarrier phase
template<size_t N>
__device__ inline void lc_mbarrier_expect_tx(lc_array<lc_ulong, N> &bar, lc_uint tx_bytes) noexcept {
    auto *p = &bar[0];
    asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;"
                 :: "r"((unsigned)__cvta_generic_to_shared(p)), "r"(tx_bytes)
                 : "memory");
}

// Non-blocking test-wait on mbarrier parity
template<size_t N>
__device__ inline bool lc_mbarrier_test_wait_parity(
    lc_array<lc_ulong, N> &bar, lc_uint phase) noexcept {
    auto *p = &bar[0];
    lc_uint result;
    asm volatile(
        "{\n\t"
        ".reg .pred P_OUT;\n\t"
        "mbarrier.test_wait.parity.acquire.cta.shared::cta.b64 P_OUT, [%1], %2;\n\t"
        "selp.b32 %0, 1, 0, P_OUT;\n\t"
        "}"
        : "=r"(result)
        : "r"((unsigned)__cvta_generic_to_shared(p)), "r"(phase)
        : "memory");
    return result != 0;
}

// Make mbarrier initializations visible to the whole cluster
__device__ inline void lc_fence_mbarrier_init() noexcept {
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

// Plain async-proxy fence (generic-proxy smem writes visible to async proxy)
__device__ inline void lc_fence_proxy_async() noexcept {
    asm volatile("fence.proxy.async;" ::: "memory");
}

// Async-proxy generic acquire fence, restricted to shared::cluster / cluster scope
__device__ inline void lc_fence_proxy_async_generic_acquire() noexcept {
    asm volatile("fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster;" ::: "memory");
}

// Async-proxy generic release fence, restricted to shared::cta / cluster scope
__device__ inline void lc_fence_proxy_async_generic_release() noexcept {
    asm volatile("fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster;" ::: "memory");
}

// Cluster barrier arrive (release semantics)
__device__ inline void lc_barrier_cluster_arrive() noexcept {
    asm volatile("barrier.cluster.arrive;" ::: "memory");
}

// Cluster barrier arrive (relaxed semantics)
__device__ inline void lc_barrier_cluster_arrive_relaxed() noexcept {
    asm volatile("barrier.cluster.arrive.relaxed;" ::: "memory");
}

// Cluster barrier wait
__device__ inline void lc_barrier_cluster_wait() noexcept {
    asm volatile("barrier.cluster.wait;" ::: "memory");
}

// Cluster barrier wait (acquire semantics)
__device__ inline void lc_barrier_cluster_wait_acquire() noexcept {
    asm volatile("barrier.cluster.wait.acquire;" ::: "memory");
}

// Try cancel — single thread block via invoke_one
template<size_t N, size_t M>
__device__ inline void lc_clc_try_cancel(lc_array<lc_uint4, N> &result, lc_array<lc_ulong, M> &bar) noexcept {
    auto *p = &result[0];
    auto *b = &bar[0];
    asm volatile("clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [%0], [%1];"
                 :: "r"((unsigned)__cvta_generic_to_shared(p)), "r"((unsigned)__cvta_generic_to_shared(b))
                 : "memory");
}

// Try cancel — multicast (cluster-wide)
template<size_t N, size_t M>
__device__ inline void lc_clc_try_cancel_multicast(lc_array<lc_uint4, N> &result, lc_array<lc_ulong, M> &bar) noexcept {
    auto *p = &result[0];
    auto *b = &bar[0];
    asm volatile("clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.multicast::cluster::all.b128 [%0], [%1];"
                 :: "r"((unsigned)__cvta_generic_to_shared(p)), "r"((unsigned)__cvta_generic_to_shared(b))
                 : "memory");
}

// Query — is canceled
template<size_t N>
__device__ inline bool lc_clc_query_is_canceled(lc_array<lc_uint4, N> &result) noexcept {
    lc_uint4 value = result[0];
    lc_uint r;
    asm volatile(
        "{\n\t"
        ".reg .b128 B128_try_cancel_response;\n\t"
        "mov.b128 B128_try_cancel_response, {%1, %2};\n\t"
        "{\n\t"
        ".reg .pred P_OUT;\n\t"
        "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 P_OUT, B128_try_cancel_response;\n\t"
        "selp.b32 %0, 1, 0, P_OUT;\n\t"
        "}\n\t"
        "}"
        : "=r"(r)
        : "l"((*reinterpret_cast<longlong2 *>(&value)).x),
          "l"((*reinterpret_cast<longlong2 *>(&value)).y)
        : "memory");
    return r != 0;
}

// Query — get first ctaid x/y/z
template<size_t N>
__device__ inline int lc_clc_query_get_ctaid_x(lc_array<lc_uint4, N> &result) noexcept {
    lc_uint4 value = result[0];
    int bx;
    asm volatile(
        "{\n\t"
        ".reg .b128 B128_try_cancel_response;\n\t"
        "mov.b128 B128_try_cancel_response, {%1, %2};\n\t"
        "clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %0, B128_try_cancel_response;\n\t"
        "}"
        : "=r"(bx)
        : "l"((*reinterpret_cast<longlong2 *>(&value)).x),
          "l"((*reinterpret_cast<longlong2 *>(&value)).y)
        : "memory");
    return bx;
}
template<size_t N>
__device__ inline int lc_clc_query_get_ctaid_y(lc_array<lc_uint4, N> &result) noexcept {
    lc_uint4 value = result[0];
    int by;
    asm volatile(
        "{\n\t"
        ".reg .b128 B128_try_cancel_response;\n\t"
        "mov.b128 B128_try_cancel_response, {%1, %2};\n\t"
        "clusterlaunchcontrol.query_cancel.get_first_ctaid::y.b32.b128 %0, B128_try_cancel_response;\n\t"
        "}"
        : "=r"(by)
        : "l"((*reinterpret_cast<longlong2 *>(&value)).x),
          "l"((*reinterpret_cast<longlong2 *>(&value)).y)
        : "memory");
    return by;
}
template<size_t N>
__device__ inline int lc_clc_query_get_ctaid_z(lc_array<lc_uint4, N> &result) noexcept {
    lc_uint4 value = result[0];
    int bz;
    asm volatile(
        "{\n\t"
        ".reg .b128 B128_try_cancel_response;\n\t"
        "mov.b128 B128_try_cancel_response, {%1, %2};\n\t"
        "clusterlaunchcontrol.query_cancel.get_first_ctaid::z.b32.b128 %0, B128_try_cancel_response;\n\t"
        "}"
        : "=r"(bz)
        : "l"((*reinterpret_cast<longlong2 *>(&value)).x),
          "l"((*reinterpret_cast<longlong2 *>(&value)).y)
        : "memory");
    return bz;
}

// Async copy wrappers (optional thin wrappers for NVRTC compatibility)
extern "C" __device__ lc_uint __nvvm_get_smem_pointer(void *);

__device__ inline void lc_pipeline_memcpy_async(
    void *dst, const void *src, size_t size) noexcept {
    auto shared_dst = __nvvm_get_smem_pointer(dst);
    switch (size) {
        case 4u:
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
                         :: "r"(shared_dst), "l"(src)
                         : "memory");
            return;
        case 8u:
            asm volatile("cp.async.ca.shared.global [%0], [%1], 8;"
                         :: "r"(shared_dst), "l"(src)
                         : "memory");
            return;
        case 16u:
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"(shared_dst), "l"(src)
                         : "memory");
            return;
        default: lc_unreachable(__FILE__, __LINE__);
    }
}
__device__ inline void lc_pipeline_commit() noexcept {
    asm volatile("cp.async.commit_group;" ::: "memory");
}
__device__ inline void lc_pipeline_wait_prior(lc_uint n) noexcept {
    switch (n) {
        case 0u: asm volatile("cp.async.wait_group 0;" ::: "memory"); return;
        case 1u: asm volatile("cp.async.wait_group 1;" ::: "memory"); return;
        case 2u: asm volatile("cp.async.wait_group 2;" ::: "memory"); return;
        case 3u: asm volatile("cp.async.wait_group 3;" ::: "memory"); return;
        case 4u: asm volatile("cp.async.wait_group 4;" ::: "memory"); return;
        case 5u: asm volatile("cp.async.wait_group 5;" ::: "memory"); return;
        case 6u: asm volatile("cp.async.wait_group 6;" ::: "memory"); return;
        case 7u: asm volatile("cp.async.wait_group 7;" ::: "memory"); return;
        default: asm volatile("cp.async.wait_group 8;" ::: "memory"); return;
    }
}

#endif

// autodiff
#define LC_GRAD_SHADOW_VARIABLE(x) auto x##_grad = lc_zero<decltype(x)>()
#define LC_MARK_GRAD(x, dx) x##_grad = dx
#define LC_GRAD(x) (x##_grad)
#define LC_ACCUM_GRAD(x_grad, dx) lc_accumulate_grad(&(x_grad), (dx))
#define LC_REQUIRES_GRAD(x) x##_grad = lc_zero<decltype(x##_grad)>()

template<typename T>
struct alignas(alignof(T) < 4u ? 4u : alignof(T)) LCPack {
    T value;
};

template<typename T>
__device__ void lc_pack_to(const T &x, LCBuffer<lc_uint> array, lc_uint idx) noexcept {
    constexpr lc_uint N = (sizeof(T) + 3u) / 4u;
    if constexpr (alignof(T) < 4u) {
        // too small to be aligned to 4 bytes
        LCPack<T> pack{};
        pack.value = x;
        auto data = reinterpret_cast<const lc_uint *>(&pack);
#pragma unroll
        for (auto i = 0u; i < N; i++) {
            array.ptr[idx + i] = data[i];
        }
    } else {
        // safe to reinterpret the pointer as lc_uint *
        auto data = reinterpret_cast<const lc_uint *>(&x);
#pragma unroll
        for (auto i = 0u; i < N; i++) {
            array.ptr[idx + i] = data[i];
        }
    }
}

template<typename T>
[[nodiscard]] __device__ T lc_unpack_from(LCBuffer<lc_uint> array, lc_uint idx) noexcept {
    if constexpr (alignof(T) <= 4u) {
        // safe to reinterpret the pointer as T *
        auto data = reinterpret_cast<const T *>(&array.ptr[idx]);
        return *data;
    } else {
        // copy to a temporary aligned buffer to avoid unaligned access
        constexpr lc_uint N = (sizeof(T) + 3u) / 4u;
        LCPack<T> x{};
        auto data = reinterpret_cast<lc_uint *>(&x);
#pragma unroll
        for (auto i = 0u; i < N; i++) {
            data[i] = array.ptr[idx + i];
        }
        return x.value;
    }
}

template<typename T>
[[nodiscard]] __device__ T lc_byte_buffer_read(LCBuffer<const lc_ubyte> buffer, lc_ulong offset) noexcept {
    lc_assume(__isGlobal(buffer.ptr));
    auto address = reinterpret_cast<lc_ulong>(buffer.ptr + offset);
#ifdef LUISA_DEBUG
    lc_check_in_bounds(offset + sizeof(T), lc_buffer_size(buffer) + 1u);
    lc_assert(address % alignof(T) == 0u && "unaligned access");
#endif
    return *reinterpret_cast<T *>(address);
}

template<typename T>
[[nodiscard]] __device__ T lc_byte_buffer_volatile_read(LCBuffer<const lc_ubyte> buffer, lc_ulong offset) noexcept {
    lc_assume(__isGlobal(buffer.ptr));
    auto address = reinterpret_cast<lc_ulong>(buffer.ptr + offset);
#ifdef LUISA_DEBUG
    lc_check_in_bounds(offset + sizeof(T), lc_buffer_size(buffer) + 1u);
    lc_assert(address % alignof(T) == 0u && "unaligned access");
#endif
    __threadfence();
    return *reinterpret_cast<T *>(address);
}

template<typename T>
__device__ void lc_byte_buffer_write(LCBuffer<lc_ubyte> buffer, lc_ulong offset, T value) noexcept {
    lc_assume(__isGlobal(buffer.ptr));
    auto address = reinterpret_cast<lc_ulong>(buffer.ptr + offset);
#ifdef LUISA_DEBUG
    lc_check_in_bounds(offset + sizeof(T), lc_buffer_size(buffer) + 1u);
    lc_assert(address % alignof(T) == 0u && "unaligned access");
#endif
    *reinterpret_cast<T *>(address) = value;
}
template<typename T>
__device__ void lc_byte_buffer_volatile_write(LCBuffer<lc_ubyte> buffer, lc_ulong offset, T value) noexcept {
    lc_assume(__isGlobal(buffer.ptr));
    auto address = reinterpret_cast<lc_ulong>(buffer.ptr + offset);
#ifdef LUISA_DEBUG
    lc_check_in_bounds(offset + sizeof(T), lc_buffer_size(buffer) + 1u);
    lc_assert(address % alignof(T) == 0u && "unaligned access");
#endif
    *(reinterpret_cast<T *>(address)) = value;
    __threadfence();
}

  [[nodiscard]] __device__ auto lc_byte_buffer_size(LCBuffer<const lc_ubyte> buffer) noexcept {
      return buffer.size_bytes;
  }

// warp intrinsics
[[nodiscard]] __device__ auto lc_warp_lane_id() noexcept {
    lc_uint ret;
    asm("mov.u32 %0, %laneid;"
        : "=r"(ret));
    return ret;
}

[[nodiscard]] __device__ constexpr auto lc_warp_size() noexcept {
    return static_cast<lc_uint>(warpSize);
}

#define LC_WARP_FULL_MASK 0xffff'ffffu
#define LC_WARP_ACTIVE_MASK __activemask()

[[nodiscard]] __device__ auto lc_warp_first_active_lane() noexcept {
// OptiX's Blackwell PTX backend does not implement optix.ptx.elect.sync.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !defined(LUISA_ENABLE_OPTIX)
    // elect.sync elects the lowest-numbered active lane and writes its lane
    // id to the destination register; p is true only for the elected lane.
    lc_uint lane;
    asm volatile("{\n\t.reg .pred p;\n\telect.sync %0|p, %1;\n\t}"
                 : "=r"(lane)
                 : "r"(LC_WARP_ACTIVE_MASK));
    return lane;
#else
    return __ffs(LC_WARP_ACTIVE_MASK) - 1u;
#endif
}

[[nodiscard]] __device__ auto lc_warp_is_first_active_lane() noexcept {
// OptiX's Blackwell PTX backend does not implement optix.ptx.elect.sync.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !defined(LUISA_ENABLE_OPTIX)
    // The predicate of elect.sync is true only for the elected (first active)
    // lane; materialize it as a 0/1 register with selp.
    lc_uint is_first;
    asm volatile("{\n\t.reg .pred p;\n\telect.sync _|p, %1;\n\tselp.u32 %0, 1, 0, p;\n\t}"
                 : "=r"(is_first)
                 : "r"(LC_WARP_ACTIVE_MASK));
    return is_first != 0u;
#else
    return lc_warp_first_active_lane() == lc_warp_lane_id();
#endif
}

#if __CUDA_ARCH__ >= 700
[[nodiscard]] __device__ auto __match_all_sync(unsigned int mask, lc_half x, int *pred) noexcept {
    return __match_all_sync(mask, static_cast<float>(x), pred);
}
#define LC_WARP_ALL_EQ_SCALAR(T)                                           \
    [[nodiscard]] __device__ auto lc_warp_active_all_equal(T x) noexcept { \
        auto mask = LC_WARP_ACTIVE_MASK;                                   \
        auto pred = 0;                                                     \
        __match_all_sync(mask, x, &pred);                                  \
        return pred != 0;                                                  \
    }
#else
#define LC_WARP_ALL_EQ_SCALAR(T)                                           \
    [[nodiscard]] __device__ auto lc_warp_active_all_equal(T x) noexcept { \
        auto mask = LC_WARP_ACTIVE_MASK;                                   \
        auto first = __ffs(mask) - 1u;                                     \
        auto x0 = __shfl_sync(mask, x, first);                             \
        return static_cast<bool>(__all_sync(mask, x == x0));               \
    }
#endif

#define LC_WARP_ALL_EQ_VECTOR2(T)                                             \
    [[nodiscard]] __device__ auto lc_warp_active_all_equal(T##2 v) noexcept { \
        return lc_make_bool2(lc_warp_active_all_equal(v.x),                   \
                             lc_warp_active_all_equal(v.y));                  \
    }

#define LC_WARP_ALL_EQ_VECTOR3(T)                                             \
    [[nodiscard]] __device__ auto lc_warp_active_all_equal(T##3 v) noexcept { \
        return lc_make_bool3(lc_warp_active_all_equal(v.x),                   \
                             lc_warp_active_all_equal(v.y),                   \
                             lc_warp_active_all_equal(v.z));                  \
    }

#define LC_WARP_ALL_EQ_VECTOR4(T)                                             \
    [[nodiscard]] __device__ auto lc_warp_active_all_equal(T##4 v) noexcept { \
        return lc_make_bool4(lc_warp_active_all_equal(v.x),                   \
                             lc_warp_active_all_equal(v.y),                   \
                             lc_warp_active_all_equal(v.z),                   \
                             lc_warp_active_all_equal(v.w));                  \
    }

#define LC_WARP_ALL_EQ(T)     \
    LC_WARP_ALL_EQ_SCALAR(T)  \
    LC_WARP_ALL_EQ_VECTOR2(T) \
    LC_WARP_ALL_EQ_VECTOR3(T) \
    LC_WARP_ALL_EQ_VECTOR4(T)

LC_WARP_ALL_EQ(lc_bool)
LC_WARP_ALL_EQ(lc_short)
LC_WARP_ALL_EQ(lc_ushort)
LC_WARP_ALL_EQ(lc_int)
LC_WARP_ALL_EQ(lc_uint)
LC_WARP_ALL_EQ(lc_long)
LC_WARP_ALL_EQ(lc_ulong)
LC_WARP_ALL_EQ(lc_float)
LC_WARP_ALL_EQ(lc_half)
LC_WARP_ALL_EQ(lc_double)// TODO

#undef LC_WARP_ALL_EQ_SCALAR
#undef LC_WARP_ALL_EQ_VECTOR2
#undef LC_WARP_ALL_EQ_VECTOR3
#undef LC_WARP_ALL_EQ_VECTOR4
#undef LC_WARP_ALL_EQ

// PTX `fns.b32`: find the n-th set bit in `mask` starting at `base` (inclusive),
// searching upward for positive `offset`; returns 0xffffffff when fewer than
// `offset` bits are set at positions >= `base`. `offset == 1` yields `base`
// itself when `mask[base]` is set (PTX ISA 6.0, sm_30+).
[[nodiscard]] __device__ auto lc_fns(lc_uint mask, lc_uint base, lc_int offset) noexcept {
    lc_uint ret;
    asm("fns.b32 %0, %1, %2, %3;"
        : "=r"(ret)
        : "r"(mask), "r"(base), "r"(offset));
    return ret;
}

template<typename T, typename F>
[[nodiscard]] __device__ auto lc_warp_active_reduce_impl(T x, F f) noexcept {
    auto mask = LC_WARP_ACTIVE_MASK;
    auto lane = lc_warp_lane_id();
    auto val = x;
    // O(log2(32)) up-sweep over the *compacted* active lanes. Every active lane
    // executes every shuffle with the same full active mask, so sparse masks
    // (for example {0, 2, 5}) can never deadlock and never form a disconnected
    // butterfly: at step `d`, the lane whose dense active rank is `r` combines
    // its value with the lane of rank `r + d` (via fns), and after `d = 16`
    // rank 0 (`__ffs(mask) - 1`) holds the reduction of all active lanes. The
    // final shuffle broadcasts that result to every active lane. No identity
    // element is needed, so the same code serves sum/product/min/max/bit ops
    // and all scalar widths (fp16/fp32/fp64/int16/int32/int64).
    #pragma unroll
    for (auto d = 1u; d < 32u; d <<= 1u) {
        auto peer = lc_fns(mask, lane, static_cast<lc_int>(d + 1u));
        auto has_peer = peer < 32u;
        auto peer_val = __shfl_sync(mask, val, has_peer ? peer : lane);
        auto combined = static_cast<T>(f(val, peer_val));
        val = has_peer ? combined : val;
    }
    auto first_lane = static_cast<lc_uint>(__ffs(mask) - 1);
    return __shfl_sync(mask, val, first_lane);
}

template<typename T>
[[nodiscard]] __device__ constexpr T lc_bit_and(T x, T y) noexcept { return x & y; }

template<typename T>
[[nodiscard]] __device__ constexpr T lc_bit_or(T x, T y) noexcept { return x | y; }

template<typename T>
[[nodiscard]] __device__ constexpr T lc_bit_xor(T x, T y) noexcept { return x ^ y; }

#define LC_WARP_REDUCE_BIT_SCALAR_FALLBACK(op, T)                               \
    [[nodiscard]] __device__ auto lc_warp_active_bit_##op(lc_##T x) noexcept {  \
        return static_cast<lc_##T>(lc_warp_active_reduce_impl(                  \
            x, [](lc_##T a, lc_##T b) noexcept { return lc_bit_##op(a, b); })); \
    }

#if __CUDA_ARCH__ >= 800
#define LC_WARP_REDUCE_BIT_SCALAR(op, T)                                           \
    [[nodiscard]] __device__ auto lc_warp_active_bit_##op(lc_##T x) noexcept {     \
        return static_cast<lc_##T>(__reduce_##op##_sync(LC_WARP_ACTIVE_MASK,       \
                                                        static_cast<lc_uint>(x))); \
    }
#else
#define LC_WARP_REDUCE_BIT_SCALAR(op, T) LC_WARP_REDUCE_BIT_SCALAR_FALLBACK(op, T)
#endif

LC_WARP_REDUCE_BIT_SCALAR(and, uint)
LC_WARP_REDUCE_BIT_SCALAR(or, uint)
LC_WARP_REDUCE_BIT_SCALAR(xor, uint)
LC_WARP_REDUCE_BIT_SCALAR(and, int)
LC_WARP_REDUCE_BIT_SCALAR(or, int)
LC_WARP_REDUCE_BIT_SCALAR(xor, int)

LC_WARP_REDUCE_BIT_SCALAR(and, ushort)
LC_WARP_REDUCE_BIT_SCALAR(or, ushort)
LC_WARP_REDUCE_BIT_SCALAR(xor, ushort)
LC_WARP_REDUCE_BIT_SCALAR(and, short)
LC_WARP_REDUCE_BIT_SCALAR(or, short)
LC_WARP_REDUCE_BIT_SCALAR(xor, short)

LC_WARP_REDUCE_BIT_SCALAR_FALLBACK(and, ulong)
LC_WARP_REDUCE_BIT_SCALAR_FALLBACK(or, ulong)
LC_WARP_REDUCE_BIT_SCALAR_FALLBACK(xor, ulong)
LC_WARP_REDUCE_BIT_SCALAR_FALLBACK(and, long)
LC_WARP_REDUCE_BIT_SCALAR_FALLBACK(or, long)
LC_WARP_REDUCE_BIT_SCALAR_FALLBACK(xor, long)

#undef LC_WARP_REDUCE_BIT_SCALAR_FALLBACK
#undef LC_WARP_REDUCE_BIT_SCALAR

#define LC_WARP_REDUCE_BIT_VECTOR(op, T)                                          \
    [[nodiscard]] __device__ auto lc_warp_active_bit_##op(lc_##T##2 v) noexcept { \
        return lc_make_##T##2(lc_warp_active_bit_##op(v.x),                       \
                              lc_warp_active_bit_##op(v.y));                      \
    }                                                                             \
    [[nodiscard]] __device__ auto lc_warp_active_bit_##op(lc_##T##3 v) noexcept { \
        return lc_make_##T##3(lc_warp_active_bit_##op(v.x),                       \
                              lc_warp_active_bit_##op(v.y),                       \
                              lc_warp_active_bit_##op(v.z));                      \
    }                                                                             \
    [[nodiscard]] __device__ auto lc_warp_active_bit_##op(lc_##T##4 v) noexcept { \
        return lc_make_##T##4(lc_warp_active_bit_##op(v.x),                       \
                              lc_warp_active_bit_##op(v.y),                       \
                              lc_warp_active_bit_##op(v.z),                       \
                              lc_warp_active_bit_##op(v.w));                      \
    }

LC_WARP_REDUCE_BIT_VECTOR(and, uint)
LC_WARP_REDUCE_BIT_VECTOR(or, uint)
LC_WARP_REDUCE_BIT_VECTOR(xor, uint)
LC_WARP_REDUCE_BIT_VECTOR(and, int)
LC_WARP_REDUCE_BIT_VECTOR(or, int)
LC_WARP_REDUCE_BIT_VECTOR(xor, int)

#undef LC_WARP_REDUCE_BIT_VECTOR

[[nodiscard]] __device__ auto lc_warp_active_bit_mask(bool pred) noexcept {
    return lc_make_uint4(__ballot_sync(LC_WARP_ACTIVE_MASK, pred), 0u, 0u, 0u);
}

[[nodiscard]] __device__ auto lc_warp_active_count_bits(bool pred) noexcept {
    return lc_popcount(__ballot_sync(LC_WARP_ACTIVE_MASK, pred));
}

[[nodiscard]] __device__ auto lc_warp_active_all(bool pred) noexcept {
    return static_cast<lc_bool>(__all_sync(LC_WARP_ACTIVE_MASK, pred));
}

[[nodiscard]] __device__ auto lc_warp_active_any(bool pred) noexcept {
    return static_cast<lc_bool>(__any_sync(LC_WARP_ACTIVE_MASK, pred));
}

[[nodiscard]] __device__ auto lc_warp_prefix_mask() noexcept {
    lc_uint ret;
    asm("mov.u32 %0, %lanemask_lt;"
        : "=r"(ret));
    return ret;
}

[[nodiscard]] __device__ auto lc_warp_prefix_count_bits(bool pred) noexcept {
    return lc_popcount(__ballot_sync(LC_WARP_ACTIVE_MASK, pred) & lc_warp_prefix_mask());
}

#define LC_WARP_READ_LANE_SCALAR(T)                                                 \
    [[nodiscard]] __device__ auto lc_warp_read_lane(lc_##T x, lc_uint i) noexcept { \
        return static_cast<lc_##T>(__shfl_sync(LC_WARP_ACTIVE_MASK, x, i));         \
    }

#define LC_WARP_READ_LANE_VECTOR2(T)                                                   \
    [[nodiscard]] __device__ auto lc_warp_read_lane(lc_##T##2 v, lc_uint i) noexcept { \
        return lc_make_##T##2(lc_warp_read_lane(v.x, i),                               \
                              lc_warp_read_lane(v.y, i));                              \
    }

#define LC_WARP_READ_LANE_VECTOR3(T)                                                   \
    [[nodiscard]] __device__ auto lc_warp_read_lane(lc_##T##3 v, lc_uint i) noexcept { \
        return lc_make_##T##3(lc_warp_read_lane(v.x, i),                               \
                              lc_warp_read_lane(v.y, i),                               \
                              lc_warp_read_lane(v.z, i));                              \
    }

#define LC_WARP_READ_LANE_VECTOR4(T)                                                   \
    [[nodiscard]] __device__ auto lc_warp_read_lane(lc_##T##4 v, lc_uint i) noexcept { \
        return lc_make_##T##4(lc_warp_read_lane(v.x, i),                               \
                              lc_warp_read_lane(v.y, i),                               \
                              lc_warp_read_lane(v.z, i),                               \
                              lc_warp_read_lane(v.w, i));                              \
    }

#define LC_WARP_READ_LANE(T)     \
    LC_WARP_READ_LANE_SCALAR(T)  \
    LC_WARP_READ_LANE_VECTOR2(T) \
    LC_WARP_READ_LANE_VECTOR3(T) \
    LC_WARP_READ_LANE_VECTOR4(T)

LC_WARP_READ_LANE(bool)
LC_WARP_READ_LANE(short)
LC_WARP_READ_LANE(ushort)
LC_WARP_READ_LANE(int)
LC_WARP_READ_LANE(uint)
LC_WARP_READ_LANE(long)
LC_WARP_READ_LANE(ulong)
LC_WARP_READ_LANE(float)
LC_WARP_READ_LANE(half)
LC_WARP_READ_LANE(double)// TODO

#undef LC_WARP_READ_LANE_SCALAR
#undef LC_WARP_READ_LANE_VECTOR2
#undef LC_WARP_READ_LANE_VECTOR3
#undef LC_WARP_READ_LANE_VECTOR4
#undef LC_WARP_READ_LANE

[[nodiscard]] __device__ auto lc_warp_read_lane(lc_float2x2 m, lc_uint i) noexcept {
    return lc_make_float2x2(lc_warp_read_lane(m[0], i),
                            lc_warp_read_lane(m[1], i));
}

[[nodiscard]] __device__ auto lc_warp_read_lane(lc_float3x3 m, lc_uint i) noexcept {
    return lc_make_float3x3(lc_warp_read_lane(m[0], i),
                            lc_warp_read_lane(m[1], i),
                            lc_warp_read_lane(m[2], i));
}

[[nodiscard]] __device__ auto lc_warp_read_lane(lc_float4x4 m, lc_uint i) noexcept {
    return lc_make_float4x4(lc_warp_read_lane(m[0], i),
                            lc_warp_read_lane(m[1], i),
                            lc_warp_read_lane(m[2], i),
                            lc_warp_read_lane(m[3], i));
}

template<typename T>
[[nodiscard]] __device__ auto lc_warp_read_first_active_lane(T x) noexcept {
    return lc_warp_read_lane(x, lc_warp_first_active_lane());
}

template<typename T>
[[nodiscard]] __device__ auto lc_warp_active_min_impl(T x) noexcept {
    return lc_warp_active_reduce_impl(x, [](T a, T b) noexcept { return lc_min(a, b); });
}
template<typename T>
[[nodiscard]] __device__ auto lc_warp_active_max_impl(T x) noexcept {
    return lc_warp_active_reduce_impl(x, [](T a, T b) noexcept { return lc_max(a, b); });
}
template<typename T>
[[nodiscard]] __device__ auto lc_warp_active_sum_impl(T x) noexcept {
    return lc_warp_active_reduce_impl(x, [](T a, T b) noexcept { return a + b; });
}
template<typename T>
[[nodiscard]] __device__ auto lc_warp_active_product_impl(T x) noexcept {
    return lc_warp_active_reduce_impl(x, [](T a, T b) noexcept { return a * b; });
}

#define LC_WARP_ACTIVE_REDUCE_SCALAR(op, T)                                \
    [[nodiscard]] __device__ auto lc_warp_active_##op(lc_##T x) noexcept { \
        return lc_warp_active_##op##_impl<lc_##T>(x);                      \
    }

#if __CUDA_ARCH__ >= 800
[[nodiscard]] __device__ auto lc_warp_active_min(lc_uint x) noexcept {
    return __reduce_min_sync(LC_WARP_ACTIVE_MASK, x);
}
[[nodiscard]] __device__ auto lc_warp_active_max(lc_uint x) noexcept {
    return __reduce_max_sync(LC_WARP_ACTIVE_MASK, x);
}
[[nodiscard]] __device__ auto lc_warp_active_sum(lc_uint x) noexcept {
    return __reduce_add_sync(LC_WARP_ACTIVE_MASK, x);
}
[[nodiscard]] __device__ auto lc_warp_active_min(lc_int x) noexcept {
    return __reduce_min_sync(LC_WARP_ACTIVE_MASK, x);
}
[[nodiscard]] __device__ auto lc_warp_active_max(lc_int x) noexcept {
    return __reduce_max_sync(LC_WARP_ACTIVE_MASK, x);
}
[[nodiscard]] __device__ auto lc_warp_active_sum(lc_int x) noexcept {
    return __reduce_add_sync(LC_WARP_ACTIVE_MASK, x);
}
[[nodiscard]] __device__ auto lc_warp_active_min(lc_ushort x) noexcept {
    return static_cast<lc_ushort>(__reduce_min_sync(LC_WARP_ACTIVE_MASK, static_cast<lc_uint>(x)));
}
[[nodiscard]] __device__ auto lc_warp_active_max(lc_ushort x) noexcept {
    return static_cast<lc_ushort>(__reduce_max_sync(LC_WARP_ACTIVE_MASK, static_cast<lc_uint>(x)));
}
[[nodiscard]] __device__ auto lc_warp_active_sum(lc_ushort x) noexcept {
    return static_cast<lc_ushort>(__reduce_add_sync(LC_WARP_ACTIVE_MASK, static_cast<lc_uint>(x)));
}
[[nodiscard]] __device__ auto lc_warp_active_min(lc_short x) noexcept {
    return static_cast<lc_short>(__reduce_min_sync(LC_WARP_ACTIVE_MASK, static_cast<lc_int>(x)));
}
[[nodiscard]] __device__ auto lc_warp_active_max(lc_short x) noexcept {
    return static_cast<lc_short>(__reduce_max_sync(LC_WARP_ACTIVE_MASK, static_cast<lc_int>(x)));
}
[[nodiscard]] __device__ auto lc_warp_active_sum(lc_short x) noexcept {
    return static_cast<lc_short>(__reduce_add_sync(LC_WARP_ACTIVE_MASK, static_cast<lc_int>(x)));
}
#else
LC_WARP_ACTIVE_REDUCE_SCALAR(min, uint)
LC_WARP_ACTIVE_REDUCE_SCALAR(max, uint)
LC_WARP_ACTIVE_REDUCE_SCALAR(sum, uint)
LC_WARP_ACTIVE_REDUCE_SCALAR(min, int)
LC_WARP_ACTIVE_REDUCE_SCALAR(max, int)
LC_WARP_ACTIVE_REDUCE_SCALAR(sum, int)
LC_WARP_ACTIVE_REDUCE_SCALAR(min, ushort)
LC_WARP_ACTIVE_REDUCE_SCALAR(max, ushort)
LC_WARP_ACTIVE_REDUCE_SCALAR(sum, ushort)
LC_WARP_ACTIVE_REDUCE_SCALAR(min, short)
LC_WARP_ACTIVE_REDUCE_SCALAR(max, short)
LC_WARP_ACTIVE_REDUCE_SCALAR(sum, short)
#endif

LC_WARP_ACTIVE_REDUCE_SCALAR(product, uint)
LC_WARP_ACTIVE_REDUCE_SCALAR(product, int)
LC_WARP_ACTIVE_REDUCE_SCALAR(product, ushort)
LC_WARP_ACTIVE_REDUCE_SCALAR(product, short)
LC_WARP_ACTIVE_REDUCE_SCALAR(min, ulong)
LC_WARP_ACTIVE_REDUCE_SCALAR(max, ulong)
LC_WARP_ACTIVE_REDUCE_SCALAR(sum, ulong)
LC_WARP_ACTIVE_REDUCE_SCALAR(product, ulong)
LC_WARP_ACTIVE_REDUCE_SCALAR(min, long)
LC_WARP_ACTIVE_REDUCE_SCALAR(max, long)
LC_WARP_ACTIVE_REDUCE_SCALAR(sum, long)
LC_WARP_ACTIVE_REDUCE_SCALAR(product, long)
LC_WARP_ACTIVE_REDUCE_SCALAR(min, float)
LC_WARP_ACTIVE_REDUCE_SCALAR(max, float)
LC_WARP_ACTIVE_REDUCE_SCALAR(sum, float)
LC_WARP_ACTIVE_REDUCE_SCALAR(product, float)
LC_WARP_ACTIVE_REDUCE_SCALAR(min, half)
LC_WARP_ACTIVE_REDUCE_SCALAR(max, half)
LC_WARP_ACTIVE_REDUCE_SCALAR(sum, half)
LC_WARP_ACTIVE_REDUCE_SCALAR(product, half)
// TODO: double
LC_WARP_ACTIVE_REDUCE_SCALAR(min, double)
LC_WARP_ACTIVE_REDUCE_SCALAR(max, double)
LC_WARP_ACTIVE_REDUCE_SCALAR(sum, double)
LC_WARP_ACTIVE_REDUCE_SCALAR(product, double)

#undef LC_WARP_ACTIVE_REDUCE_SCALAR

#define LC_WARP_ACTIVE_REDUCE_VECTOR2(op, T)                                  \
    [[nodiscard]] __device__ auto lc_warp_active_##op(lc_##T##2 v) noexcept { \
        return lc_make_##T##2(lc_warp_active_##op(v.x),                       \
                              lc_warp_active_##op(v.y));                      \
    }

#define LC_WARP_ACTIVE_REDUCE_VECTOR3(op, T)                                  \
    [[nodiscard]] __device__ auto lc_warp_active_##op(lc_##T##3 v) noexcept { \
        return lc_make_##T##3(lc_warp_active_##op(v.x),                       \
                              lc_warp_active_##op(v.y),                       \
                              lc_warp_active_##op(v.z));                      \
    }

#define LC_WARP_ACTIVE_REDUCE_VECTOR4(op, T)                                  \
    [[nodiscard]] __device__ auto lc_warp_active_##op(lc_##T##4 v) noexcept { \
        return lc_make_##T##4(lc_warp_active_##op(v.x),                       \
                              lc_warp_active_##op(v.y),                       \
                              lc_warp_active_##op(v.z),                       \
                              lc_warp_active_##op(v.w));                      \
    }

#define LC_WARP_ACTIVE_REDUCE(T)              \
    LC_WARP_ACTIVE_REDUCE_VECTOR2(min, T)     \
    LC_WARP_ACTIVE_REDUCE_VECTOR3(min, T)     \
    LC_WARP_ACTIVE_REDUCE_VECTOR4(min, T)     \
    LC_WARP_ACTIVE_REDUCE_VECTOR2(max, T)     \
    LC_WARP_ACTIVE_REDUCE_VECTOR3(max, T)     \
    LC_WARP_ACTIVE_REDUCE_VECTOR4(max, T)     \
    LC_WARP_ACTIVE_REDUCE_VECTOR2(sum, T)     \
    LC_WARP_ACTIVE_REDUCE_VECTOR3(sum, T)     \
    LC_WARP_ACTIVE_REDUCE_VECTOR4(sum, T)     \
    LC_WARP_ACTIVE_REDUCE_VECTOR2(product, T) \
    LC_WARP_ACTIVE_REDUCE_VECTOR3(product, T) \
    LC_WARP_ACTIVE_REDUCE_VECTOR4(product, T)

LC_WARP_ACTIVE_REDUCE(uint)
LC_WARP_ACTIVE_REDUCE(int)
LC_WARP_ACTIVE_REDUCE(ushort)
LC_WARP_ACTIVE_REDUCE(short)
LC_WARP_ACTIVE_REDUCE(ulong)
LC_WARP_ACTIVE_REDUCE(long)
LC_WARP_ACTIVE_REDUCE(float)
LC_WARP_ACTIVE_REDUCE(half)
LC_WARP_ACTIVE_REDUCE(double)// TODO

#undef LC_WARP_ACTIVE_REDUCE_VECTOR2
#undef LC_WARP_ACTIVE_REDUCE_VECTOR3
#undef LC_WARP_ACTIVE_REDUCE_VECTOR4
#undef LC_WARP_ACTIVE_REDUCE

[[nodiscard]] __device__ auto lc_warp_prev_active_lane() noexcept {
    auto mask = 0u;
    asm("mov.u32 %0, %lanemask_lt;"
        : "=r"(mask));
    return (lc_warp_size() - 1u) - __clz(LC_WARP_ACTIVE_MASK & mask);
}

template<typename T, typename F>
[[nodiscard]] __device__ auto lc_warp_prefix_reduce_impl(T x, T unit, F f) noexcept {
    auto mask = LC_WARP_ACTIVE_MASK;
    auto lane = lc_warp_lane_id();
    auto result = unit;
    // Exclusive scan over the sparse physical mask. Every active lane executes
    // every shuffle; only the accumulation is lane-dependent.
    for (auto source = 0u; source < lc_warp_size(); ++source) {
        auto value = __shfl_sync(mask, x, source);
        if (source < lane && (mask & (1u << source)) != 0u) {
            result = f(result, value);
        }
    }
    return result;
}

template<typename T>
[[nodiscard]] __device__ auto lc_warp_prefix_sum_impl(T x) noexcept {
    return lc_warp_prefix_reduce_impl(x, static_cast<T>(0), [](T a, T b) noexcept { return a + b; });
}

template<typename T>
[[nodiscard]] __device__ auto lc_warp_prefix_product_impl(T x) noexcept {
    return lc_warp_prefix_reduce_impl(x, static_cast<T>(1), [](T a, T b) noexcept { return a * b; });
}

#define LC_WARP_PREFIX_REDUCE_SCALAR(op, T)                                \
    [[nodiscard]] __device__ auto lc_warp_prefix_##op(lc_##T x) noexcept { \
        return lc_warp_prefix_##op##_impl<lc_##T>(x);                      \
    }

#define LC_WARP_PREFIX_REDUCE_VECTOR2(op, T)                                  \
    [[nodiscard]] __device__ auto lc_warp_prefix_##op(lc_##T##2 v) noexcept { \
        return lc_make_##T##2(lc_warp_prefix_##op(v.x),                       \
                              lc_warp_prefix_##op(v.y));                      \
    }

#define LC_WARP_PREFIX_REDUCE_VECTOR3(op, T)                                  \
    [[nodiscard]] __device__ auto lc_warp_prefix_##op(lc_##T##3 v) noexcept { \
        return lc_make_##T##3(lc_warp_prefix_##op(v.x),                       \
                              lc_warp_prefix_##op(v.y),                       \
                              lc_warp_prefix_##op(v.z));                      \
    }

#define LC_WARP_PREFIX_REDUCE_VECTOR4(op, T)                                  \
    [[nodiscard]] __device__ auto lc_warp_prefix_##op(lc_##T##4 v) noexcept { \
        return lc_make_##T##4(lc_warp_prefix_##op(v.x),                       \
                              lc_warp_prefix_##op(v.y),                       \
                              lc_warp_prefix_##op(v.z),                       \
                              lc_warp_prefix_##op(v.w));                      \
    }

#define LC_WARP_PREFIX_REDUCE(T)              \
    LC_WARP_PREFIX_REDUCE_SCALAR(sum, T)      \
    LC_WARP_PREFIX_REDUCE_SCALAR(product, T)  \
    LC_WARP_PREFIX_REDUCE_VECTOR2(sum, T)     \
    LC_WARP_PREFIX_REDUCE_VECTOR2(product, T) \
    LC_WARP_PREFIX_REDUCE_VECTOR3(sum, T)     \
    LC_WARP_PREFIX_REDUCE_VECTOR3(product, T) \
    LC_WARP_PREFIX_REDUCE_VECTOR4(sum, T)     \
    LC_WARP_PREFIX_REDUCE_VECTOR4(product, T)

LC_WARP_PREFIX_REDUCE(uint)
LC_WARP_PREFIX_REDUCE(int)
LC_WARP_PREFIX_REDUCE(ushort)
LC_WARP_PREFIX_REDUCE(short)
LC_WARP_PREFIX_REDUCE(ulong)
LC_WARP_PREFIX_REDUCE(long)
LC_WARP_PREFIX_REDUCE(float)
LC_WARP_PREFIX_REDUCE(half)
LC_WARP_PREFIX_REDUCE(double)// TODO

#undef LC_WARP_PREFIX_REDUCE_SCALAR
#undef LC_WARP_PREFIX_REDUCE_VECTOR2
#undef LC_WARP_PREFIX_REDUCE_VECTOR3
#undef LC_WARP_PREFIX_REDUCE_VECTOR4
#undef LC_WARP_PREFIX_REDUCE

struct LCPrintBufferContent {
    lc_ulong size;
    lc_ubyte data[1];
};

struct LCPrintBuffer {
    lc_ulong capacity;
    LCPrintBufferContent *__restrict__ content;
};

#ifdef LUISA_ENABLE_OPTIX
#define LC_PRINT_BUFFER (params.print_buffer)
#else
#define LC_PRINT_BUFFER (print_buffer)
#endif

template<typename T>
__device__ void lc_print_impl(LCPrintBuffer buffer, T value) noexcept {
    if (buffer.capacity == 0u || buffer.content == nullptr) { return; }
    auto offset = atomicAdd(&buffer.content->size, sizeof(T));
    if (offset + sizeof(T) <= buffer.capacity) {
        auto ptr = buffer.content->data + offset;
        memcpy(ptr, &value, sizeof(T));
    }
}

#define LC_DECODE_STRING_FROM_ID(str_id) ((const char *)&(lc_string_data[lc_string_offsets[str_id]]))
