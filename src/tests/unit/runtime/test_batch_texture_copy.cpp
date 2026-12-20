// Verify every byte of every mip, including untouched texels, against a
// host oracle independent of the command encoder and backend read layout.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <thread>
#include <luisa/backends/ext/pinned_memory_ext.hpp>
#include <cstring>
#include <luisa/luisa-compute.h>
#include <luisa/runtime/rhi/device_execution_info.h>
#include "../../../backends/common/texture_transfer.h"

using namespace luisa;
using namespace luisa::compute;

namespace {

void test_contract() {
    static_assert(!is_block_compressed(PixelStorage::BYTE4_SRGB));
    static_assert(!is_block_compressed(PixelFormat::RGBA8SRGB));
    static_assert(is_block_compressed(PixelStorage::BC7_SRGB));
    static_assert(is_block_compressed(PixelStorage::ASTC_4x4));
    auto legacy = DeviceExecutionInfo::decode("model=3 batch_copy_cmd=1");
    LUISA_ASSERT(legacy && legacy->batch_copy_cmd && !legacy->stream_signal_event_cmd);
    LUISA_ASSERT(!DeviceExecutionInfo::decode("model=3 stream_signal_event_cmd=2"));
    LUISA_ASSERT(!DeviceExecutionInfo::decode("model=3 stream_signal_event_cmd=0 stream_signal_event_cmd=1"));
    auto p = DeviceExecutionInfo{.model = DeviceExecutionInfo::Model::GPU,
                                 .stream_signal_event_cmd = true};
    auto independent = DeviceExecutionInfo::decode(p.encode());
    LUISA_ASSERT(independent && independent->stream_signal_event_cmd && !independent->batch_copy_cmd);

    using transfer::checked_layout;
    auto bc = PixelStorage::BC4;
    auto size = make_uint3(10u, 10u, 1u);
    BufferToTextureCopyRegion r{24u, 12u, 8u, 0u, {4u, 4u, 0u}, {6u, 6u, 1u}};
    auto l = checked_layout(bc, r, size, 24u, 40u);
    LUISA_ASSERT(l && l->row_bytes == 16u && l->row_pitch == 24u && l->span_bytes == 40u);
    LUISA_ASSERT(!checked_layout(bc, r, size, 24u, 39u));
    LUISA_ASSERT(!checked_layout(bc, r, size, 32u, 40u));
    LUISA_ASSERT(!checked_layout(bc, r, size, 24u, UINT64_MAX));
    LUISA_ASSERT(!checked_layout(bc, r, make_uint3(11u, 10u, 1u), 24u, 40u));
    r.texture_offset.x = 1u;
    LUISA_ASSERT(!checked_layout(bc, r, size, 24u, 40u));
    r = {0u, 0u, 0u, 0u, {0u, 0u, 0u}, {7u, 9u, 1u}};
    l = checked_layout(PixelStorage::ASTC_8x8, r, r.texture_extent, 0u, 32u);
    LUISA_ASSERT(l && l->rows == 2u && l->row_bytes == 16u && l->span_bytes == 32u);
    l = checked_layout(PixelStorage::BYTE4_SRGB, r, r.texture_extent, 0u, 252u);
    LUISA_ASSERT(l && l->rows == 9u && l->row_bytes == 28u && l->span_bytes == 252u);
    r = {0, 0, 0, 0, make_uint3(0u), make_uint3(UINT32_MAX)};
    LUISA_ASSERT(!checked_layout(PixelStorage::FLOAT4, r, r.texture_extent, 0u, UINT64_MAX));
}

// Reusing a download's host range for an upload can split one list into
// multiple submissions. An observer on another stream may use the atlas
// as soon as the *list* signal completes, even while dispatch is returning.
bool check_split_signal(Device &device) {
    constexpr uint count = 1u << 20u;
    constexpr uint value = 0x809af337u;
    luisa::vector<uint> input(count, value), tmp(count, 0u);
    std::array<uint, 2048u> output{};
    auto producer = device.create_stream(StreamTag::COPY);
    auto consumer = device.create_stream(StreamTag::COPY);
    auto event = device.create_event();
    auto prefix = device.create_buffer<uint>(count);
    auto source = device.create_buffer<uint>(count);
    auto atlas = device.create_image<float>(PixelStorage::BC7, 128u, 64u, 1u);
    producer << prefix.copy_from(input.data()) << source.copy_from(tmp.data())
             << atlas.copy_from(output.data()) << synchronize();
    auto done = event.signal();
    CommandList list;
    list << prefix.copy_to(tmp.data())
         << luisa::make_unique<StreamSignalEventCommand>(done.handle, done.fence)
         << source.copy_from(tmp.data())
         << source.copy_to(tmp.data())
         << prefix.copy_from(tmp.data());
    luisa::vector<BufferToTextureCopyRegion> pages{
        {4096u, 0u, 0u, 0u, {0u, 0u, 0u}, {64u, 64u, 1u}},
        {0u, 0u, 0u, 0u, {64u, 0u, 0u}, {64u, 64u, 1u}}};
    list << luisa::make_unique<BatchBufferToTextureCopyCommand>(
        prefix.handle(), 0u, sizeof(output), atlas.handle(),
        atlas.storage(), std::move(pages));

    std::atomic<bool> ready{false};
    std::thread observer{[&] {
        ready.store(true, std::memory_order_release);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds{30};
        while (!event.is_completed(done.fence)) {
            LUISA_ASSERT(std::chrono::steady_clock::now() < deadline, "Missing list signal.");
            std::this_thread::yield();
        }
        consumer << event.wait(done.fence) << atlas.copy_to(output.data()) << synchronize();
    }};
    while (!ready.load(std::memory_order_acquire)) { std::this_thread::yield(); }
    producer << list.commit() << synchronize();
    observer.join();
    std::array<uint, 2048u> final{};
    producer << atlas.copy_to(final.data()) << synchronize();
    const auto matches = [](uint v) { return v == value; };
    const auto a = std::count_if(output.begin(), output.end(), matches);
    const auto b = std::count_if(final.begin(), final.end(), matches);
    LUISA_INFO("Split list: observer={} final={} expected={}.", a, b, final.size());
    return a == final.size() && b == final.size();
}

void test_host_staging(Device &device) {
    auto ext = device.extension<PinnedMemoryExt>();
    LUISA_ASSERT(ext != nullptr);
    alignas(64) std::array<uint, 66> data{};
    auto stream = device.create_stream(StreamTag::COPY);
    auto owned = ext->allocate_pinned_memory<uint>(64u, {.host_cached_upload = true});
    LUISA_ASSERT(owned && owned.native_handle() != nullptr);
    auto dst = static_cast<uint *>(owned.native_handle());
    for (uint pass = 1u; pass <= 2u; ++pass) {
        auto [owner, view] = ext->pin_host_memory(data.data() + 1u, 64u);
        for (uint i = 0u; i < 64u; ++i) { data[i + 1u] = pass * 512u + i; }
        stream << view.copy_to(owned.view()) << synchronize();
        LUISA_ASSERT(std::equal(dst, dst + 64u, data.begin() + 1u));
        std::fill_n(dst, 64u, pass);
        stream << owned.view().copy_to(view) << synchronize();
        LUISA_ASSERT(data.front() == 0u && data.back() == 0u);
        LUISA_ASSERT(std::all_of(data.begin() + 1u, data.end() - 1u,
                                 [pass](uint v) { return v == pass; }));
    }
}

// The standard command denotes a single tightly packed region. In
// particular, an upload must preserve neighbours outside that rectangle.
void check_single_region(Device &device, StreamTag tag, PixelStorage storage) {
    const auto block = storage == PixelStorage::BC7 ? 4u : 1u;
    const auto rows = 64u / block;
    constexpr auto pitch = 256u;
    constexpr auto offset = 512u;
    auto stream = device.create_stream(tag);
    auto image = device.create_image<float>(storage, 128u, 128u, 1u);
    luisa::vector<uint8_t> expected(pitch * 4u * rows, 0xa7u);
    luisa::vector<uint8_t> source(expected.size() + offset, 0x5bu);
    luisa::vector<uint8_t> actual(expected.size());
    luisa::vector<uint8_t> restored(expected.size());
    auto buffer = device.create_buffer<uint>(source.size() / sizeof(uint));
    for (auto i = 0u; i < rows * pitch; ++i) {
        source[offset + i] = static_cast<uint8_t>(17u * i + (i >> 8u));
    }
    // Alternate writes and reads on the same mip without a submission
    // boundary. The first read must see the patch and the second its removal.
    stream << image.copy_from(expected.data()) << buffer.copy_from(source.data())
           << luisa::make_unique<BufferToTextureCopyCommand>(
                  buffer.handle(), offset, image.handle(), storage, 0u,
                  make_uint3(64u, 64u, 1u), make_uint3(64u, 64u, 0u))
           << image.copy_to(actual.data())
           << image.copy_from(expected.data()) << image.copy_to(restored.data()) << synchronize();
    LUISA_ASSERT(restored == expected, "Texture readback did not observe the replacement upload.");
    for (auto y = 0u; y < rows; ++y) {
        std::memcpy(expected.data() + ((rows + y) * 2u + 1u) * pitch,
                    source.data() + offset + y * pitch, pitch);
    }
    LUISA_ASSERT(actual == expected, "Single-region texture copy did not preserve the destination.");
}

template<typename Texture>
void check(Device &device, Texture &tex, uint3 base, uint levels, uint block, uint unit,
           luisa::vector<BufferToTextureCopyRegion> regions, StreamTag stream_tag,
           bool individual = false) {
    auto stream = device.create_stream(stream_tag);
    auto consumer = device.create_stream();
    auto done = device.create_event();
    auto ready = device.create_event();
    auto blocks = [block](uint n) { return (n + block - 1u) / block; };
    using Bytes = luisa::vector<uint8_t>;
    luisa::vector<Bytes> initial, expected, result;
    for (uint i = 0u; i < levels; ++i) {
        const auto s = luisa::max(base >> i, 1u);
        const auto bytes = blocks(s.x) * blocks(s.y) * s.z * unit;
        initial.emplace_back(bytes, static_cast<uint8_t>(0xacu + i));
        expected.emplace_back(initial.back());
        result.emplace_back(bytes, 0u);
    }
    Bytes input(256u * 1024u);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<uint8_t>(i * 37u + (i >> 7u) * 19u + (i >> 13u));
    }
    auto buf = device.create_buffer<uint>(input.size() / sizeof(uint));
    uint64_t first = input.size(), end = 0u;
    for (auto const &r : regions) {
        auto s = luisa::max(base >> r.mip_level, 1u);
        auto p = r.texture_offset;
        auto e = r.texture_extent;
        auto stride = blocks(r.buffer_row_length ? r.buffer_row_length : e.x);
        auto height = blocks(r.buffer_image_height ? r.buffer_image_height : e.y);
        for (uint z = 0u; z < e.z; ++z) {
            for (uint y = 0u; y < blocks(e.y); ++y) {
                auto src = r.buffer_offset + ((z * height + y) * stride) * unit;
                auto dst = (((p.z + z) * blocks(s.y) + p.y / block + y) *
                            blocks(s.x) + p.x / block) * unit;
                auto bytes = blocks(e.x) * unit;
                first = std::min(first, src);
                end = std::max(end, src + bytes);
                LUISA_ASSERT(end <= input.size() && dst + bytes <= expected[r.mip_level].size());
                std::memcpy(expected[r.mip_level].data() + dst, input.data() + src, bytes);
            }
        }
    }
    for (uint i = 0u; i < levels; ++i) {
        consumer << tex.view(i).copy_from(luisa::span{initial[i]});
    }
    consumer << ready.signal();
    auto sig = done.signal();
    auto fence = sig.fence;
    CommandList list;
    list << buf.copy_from(luisa::span{input})
         << luisa::make_unique<BatchBufferToTextureCopyCommand>(
                buf.handle(), 0u, 0u, tex.handle(), tex.storage(),
                luisa::vector<BufferToTextureCopyRegion>{})
         << luisa::make_unique<StreamSignalEventCommand>(sig.handle, fence);
    if (individual) {
        for (auto const &r : regions) {
            LUISA_ASSERT(r.buffer_row_length == 0u && r.buffer_image_height == 0u);
            list << luisa::make_unique<BufferToTextureCopyCommand>(
                        buf.handle(), r.buffer_offset, tex.handle(), tex.storage(),
                        r.mip_level, r.texture_extent, r.texture_offset);
        }
    } else {
        list << luisa::make_unique<BatchBufferToTextureCopyCommand>(
                    buf.handle(), first, end - first, tex.handle(), tex.storage(), std::move(regions));
    }
    stream << ready.wait() << list.commit();
    consumer << done.wait(fence);
    for (uint i = 0u; i < levels; ++i) {
        consumer << tex.view(i).copy_to(luisa::span{result[i]});
    }
    consumer << synchronize();
    stream << synchronize();
    LUISA_ASSERT(done.is_completed(fence));
    for (uint i = 0u; i < levels; ++i) {
        for (size_t b = 0u; b < expected[i].size(); ++b) {
            LUISA_ASSERT(expected[i][b] == result[i][b],
                         "Storage {}, mip {}, byte {}: expected {}, got {}.",
                         to_underlying(tex.storage()), i, b, expected[i][b], result[i][b]);
        }
    }
    LUISA_INFO("{} copy verified: storage {}, {} mip(s), {}D, stream {}.",
               individual ? "Single" : "Batch",
               to_underlying(tex.storage()), levels, base.z == 1u ? 2 : 3, to_underlying(stream_tag));
}

}// namespace

int main(int argc, char **argv) {
    test_contract();
    if (argc == 1) { return 0; }
    Context context{argv[0]};
    auto device = context.create_device(argv[1], nullptr, argc > 2 && std::string_view{argv[2]} == "--validation");
    auto caps = device.query<DeviceExecutionInfo>();
    LUISA_ASSERT(caps && caps->batch_copy_cmd && caps->stream_signal_event_cmd,
                 "Test requires both batch copy and submission signals.");
    if (caps->model == DeviceExecutionInfo::Model::SCALAR_CPU ||
        caps->model == DeviceExecutionInfo::Model::VECTOR_CPU) {
        test_host_staging(device);
    }
    LUISA_ASSERT(check_split_signal(device), "List signalled before its last copy.");
    for (auto tag : {StreamTag::COPY, StreamTag::COMPUTE}) {
        check_single_region(device, tag, PixelStorage::BYTE4);
        check_single_region(device, tag, PixelStorage::BC7);
        for (auto storage : {PixelStorage::BYTE4, PixelStorage::BC1, PixelStorage::BC2,
                             PixelStorage::BC3, PixelStorage::BC4, PixelStorage::BC5,
                             PixelStorage::BC6, PixelStorage::BC7, PixelStorage::BC7_SRGB}) {
            const auto bc = storage != PixelStorage::BYTE4;
            const auto small = storage == PixelStorage::BC4 || storage == PixelStorage::BC1;
            auto tex = device.create_image<float>(storage, 128u, 64u, 7u);
            check(device, tex, make_uint3(128u, 64u, 1u), 7u, bc ? 4u : 1u,
                  !bc ? 4u : (small ? 8u : 16u),
                  {{65536u, 0u, 0u, 0u, {0u, 0u, 0u}, {64u, 64u, 1u}},
                   {512u, 36u, 32u, 1u, {12u, 8u, 0u}, {16u, 12u, 1u}},
                   {48u, 0u, 0u, 6u, {0u, 0u, 0u}, {2u, 1u, 1u}},
                   {8208u, 0u, 0u, 0u, {76u, 20u, 0u}, {24u, 16u, 1u}}}, tag);
            // Uniform batches can lower to a single scatter dispatch. Keep
            // gaps, source padding and a permuted destination in the oracle.
            luisa::vector<BufferToTextureCopyRegion> tiles;
            for (uint i = 0u; i < 64u; ++i) {
                const auto k = (37u * i + 13u) % 64u;
                tiles.emplace_back(BufferToTextureCopyRegion{
                    48u + 512u * i, 12u, 12u, 0u, {(k % 8u) * 16u, (k / 8u) * 8u, 0u}, {8u, 8u, 1u}});
            }
            check(device, tex, make_uint3(128u, 64u, 1u), 7u, bc ? 4u : 1u,
                  !bc ? 4u : (small ? 8u : 16u), std::move(tiles), tag);

            // Tight rows intentionally do not meet legacy pitch or offset alignment.
            check(device, tex, make_uint3(128u, 64u, 1u), 7u, bc ? 4u : 1u,
                  !bc ? 4u : (small ? 8u : 16u),
                  {{48u, 0u, 0u, 1u, {4u, 12u, 0u}, {12u, 8u, 1u}},
                   {8208u, 0u, 0u, 6u, {0u, 0u, 0u}, {2u, 1u, 1u}}}, tag, true);
        }
        auto vol = device.create_volume<float>(PixelStorage::FLOAT1, 32u, 16u, 8u, 2u);
        check(device, vol, make_uint3(32u, 16u, 8u), 2u, 1u, 4u,
              {{20u, 17u, 11u, 0u, {3u, 4u, 2u}, {9u, 7u, 3u}},
               {4100u, 0u, 0u, 1u, {2u, 1u, 1u}, {7u, 3u, 2u}}}, tag);
        check(device, vol, make_uint3(32u, 16u, 8u), 2u, 1u, 4u,
              {{20u, 0u, 0u, 0u, {3u, 4u, 2u}, {9u, 7u, 3u}},
               {4100u, 0u, 0u, 1u, {2u, 1u, 1u}, {7u, 3u, 2u}}}, tag, true);
    }
    return 0;
}
