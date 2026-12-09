// Benchmark for the direct-storage extension
// (include/luisa/backends/ext/dstorage_ext.hpp).
//
// What is measured
// ----------------
// Ten transfer patterns are replayed twice: once from a backing *file* on disk
// (`DStorageStreamOption{DStorageStreamSource::FileSource, ...}`) and once from
// *pinned host memory* (`MemorySource`), both ending in the very same GPU
// destination buffer. Every case moves byte-identical payloads, so the two
// columns differ only in the source path the backend takes (native
// DirectStorage file queue vs. memory queue / host staging).
//
// Patterns
//   large single ordered     one whole-file request (large_bytes, default 256 MiB)
//   large chunked ordered    16 MiB chunks, chunk i -> destination slot i
//   large chunked unordered  the same chunks, source order shuffled
//   frag 4k ordered          1024 back-to-back 4 KiB fragments
//   frag 4k unordered        1024 distinct 4 KiB pages spread over the whole file
//   frag 64k ordered         1024 back-to-back 64 KiB fragments
//   frag 64k unordered       1024 distinct 64 KiB blocks spread over the whole file
//   multifile 64k ordered    one 64 KiB request per file, files in order
//   multifile 64k unordered  one 64 KiB request per file, file order shuffled
//   frag 64k strict ordered  one 64 KiB request per *submission*, synchronizing
//                            after each one (per-request latency, no batching)
// The `unordered` variants scramble the *source* order only; the destination
// slots stay in submission order, so a correct implementation always reproduces
// the source data regardless of the permutation.
//
// Timing
// ------
// The command list is built *before* `Clock::tic()`, so the measured interval is
// "submit + execute + wait" and never command recording. For the strict case the
// pre-built vector of single-command lists is committed one at a time with a
// `synchronize()` in between, which is what a latency-bound caller does.
//
// Verification
// ------------
// Unless `--no-verify` is given, every case is replayed once after timing onto a
// destination buffer pre-filled with a 0xA5 sentinel, read back through a
// separate compute stream and compared byte for byte with the host-side source
// data. A mismatch is reported with the case, request index, byte offset and the
// expected/actual byte, and turns the process exit code into 1.
//
// Backend notes
// -------------
// * DirectStorage applies `DStorageStreamOption::staging_buffer_size`
//   process-globally, latched by the *first* `create_stream()` call, so both
//   streams are created with the very same `staging_bytes`.
// * `DSTORAGE_MAX_QUEUE_CAPACITY` is 8192, so `--frag-count` is clamped to
//   4096 to stay safely below the native queue capacity.
// * A `DStorageFile` (opened file or pinned memory range) must outlive every
//   read submitted from it: the whole benchmark lives in one explicit inner
//   scope whose exit destroys the files and streams *before* the temporary
//   directory is removed (Windows cannot delete open files).
//
// Usage
// -----
// benchmark_dstorage <backend:cuda|dx|vk> [options]
//   --rounds N        timed iterations per case      (default: 5)
//   --warmup N        warmup iterations per case     (default: 1)
//   --large-mb N      backing file/buffer size, MiB  (default: 256, >= 16, % 16 == 0)
//   --staging-mb N    staging buffer size, MiB       (default: 64)
//   --frag-count N    fragments for the sub-view tests (default: 1024, max: 4096)
//   --small-files N   separate 64 KiB files/buffers  (default: 256, max: 2048)
//   --strict-count N  64 KiB requests for the strict tests (default: 128, max: 1024)
//   --dir PATH        temp directory (default: temp_directory_path()/luisa_dstorage_bench)
//   --keep-files      keep the temporary files on exit
//   --no-verify       skip the GPU readback verification
//   --csv PATH        write the results as CSV
//
// Examples:
//   xmake run benchmark_dstorage dx
//   xmake run benchmark_dstorage vk --rounds 10 --frag-count 2048 --csv dst.csv
//   xmake run benchmark_dstorage cuda --large-mb 512 --staging-mb 32

#include "ut/ut.hpp"// boost.ut cfg used by test_device.h
#include "test_device.h"

#include <luisa/backends/ext/dstorage_ext.hpp>
#include <luisa/core/clock.h>
#include <luisa/core/fiber.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/algorithm.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/command_list.h>
#include <luisa/runtime/stream.h>

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <random>
#include <string>
#include <string_view>

using namespace luisa;
using namespace luisa::compute;

namespace {

constexpr size_t kMiB = 1024ull * 1024ull;
constexpr size_t kFragment4K = 4ull * 1024ull;
constexpr size_t kFragment64K = 64ull * 1024ull;
constexpr size_t kLargeChunk = 16ull * kMiB;
/// Hard clamps applied to the request counts below: `DSTORAGE_MAX_QUEUE_CAPACITY`
/// is 0x2000 (8192), the native DirectStorage queue capacity, so a single
/// submitted batch of requests must stay well below it.
constexpr size_t kMaxFragmentCount = 4096ull;
constexpr size_t kMaxSmallFiles = 2048ull;
constexpr size_t kMaxStrictCount = 1024ull;
constexpr size_t kMinLargeMb = 16ull;
/// Sentinel byte a destination range is pre-filled with before verification.
constexpr uint8_t kSentinel = 0xA5u;

struct Options {
    size_t rounds{5u};
    size_t warmup{1u};
    size_t large_mb{256u};
    size_t staging_mb{64u};
    size_t frag_count{1024u};
    size_t small_files{256u};
    size_t strict_count{128u};
    std::filesystem::path dir{};
    bool keep_files{false};
    bool verify{true};
    /// `--batch`: record one `DStorageReadBatchCommand` per case instead of one
    /// `DStorageReadCommand` per request (the phase-1 batched read path).
    bool batch{false};
    /// `--batch-unordered`: also flag the batch with
    /// `DStorageBatchFlags::UnorderedDestinations`.  Every benchmark case writes
    /// pairwise disjoint destination ranges, which is exactly what the flag allows.
    bool batch_unordered{false};
    std::string csv_path{};
};

/// One read request: `size` bytes from `src_offset` of source `file_index` into
/// `dst_offset` of the GPU destination buffer. `file_index` is 0 for the
/// single-source cases (the big file / pinned big buffer) and the small
/// file/buffer index for the multi-file cases.
struct ReadOp {
    size_t file_index;
    size_t src_offset;
    size_t dst_offset;
    size_t size;
};

enum class CaseSource : uint8_t {
    Disk,
    Host
};

struct Case {
    luisa::string name;
    luisa::string pattern;
    CaseSource source{CaseSource::Disk};
    luisa::vector<ReadOp> ops;
    size_t total_bytes{0u};
    size_t request_bytes{0u};
    bool multi{false};
    bool strict{false};
};

struct CaseResult {
    luisa::string name;
    luisa::string source;
    luisa::string pattern;
    size_t requests{0u};
    size_t request_bytes{0u};
    size_t total_bytes{0u};
    double first_ms{0.0};
    double min_ms{0.0};
    double median_ms{0.0};
    double mean_ms{0.0};
    double max_ms{0.0};
    double gbps{0.0};
    double requests_per_s{0.0};
    bool verified{true};
};

struct Statistics {
    double min{0.0};
    double median{0.0};
    double mean{0.0};
    double max{0.0};
};

[[nodiscard]] size_t parse_uint(const char *text, const char *name, size_t minimum) noexcept {
    auto input = std::string_view{text};
    size_t value{};
    auto result = std::from_chars(input.data(), input.data() + input.size(), value);
    LUISA_ASSERT(result.ec == std::errc{} && result.ptr == input.data() + input.size() && value >= minimum,
                 "{} must be an integer >= {}, got \"{}\".", name, minimum, text);
    return value;
}

[[nodiscard]] size_t parse_positive(const char *text, const char *name) noexcept {
    return parse_uint(text, name, 1u);
}

/// Deterministic 32-bit pattern word. `salt == 0` yields exactly
/// `index * 2654435761u ^ 0x9e3779b9u`, i.e. a unique word per 4-byte offset.
[[nodiscard]] uint32_t pattern_word(size_t index, size_t salt) noexcept {
    auto mixing = 0x9e3779b9u + static_cast<uint32_t>(salt * 0x85ebca6bu);
    return static_cast<uint32_t>(index) * 2654435761u ^ mixing;
}

/// Fill `data` with `pattern_word(i, salt)` for word `i`. `std::memcpy` keeps the
/// store alignment-agnostic so the byte buffer needs no special alignment.
void fill_pattern(uint8_t *data, size_t size_bytes, size_t salt) noexcept {
    auto word_count = size_bytes / sizeof(uint32_t);
    for (auto i = size_t{0u}; i < word_count; i++) {
        auto word = pattern_word(i, salt);
        std::memcpy(data + i * sizeof(uint32_t), &word, sizeof(word));
    }
    for (auto i = word_count * sizeof(uint32_t); i < size_bytes; i++) {
        data[i] = static_cast<uint8_t>(pattern_word(i, salt));
    }
}

/// Fisher-Yates on the raw `mt19937_64` output: no `std::uniform_int_distribution`
/// (whose mapping is implementation-defined) is involved, so the permutation is
/// bit-identical on every platform and standard library.
void deterministic_shuffle(luisa::vector<size_t> &values, uint64_t seed) noexcept {
    std::mt19937_64 rng{seed};
    for (auto i = values.size(); i > 1u; i--) {
        auto j = static_cast<size_t>(rng() % i);
        std::swap(values[i - 1u], values[j]);
    }
}

[[nodiscard]] luisa::vector<size_t> iota_vector(size_t count) noexcept {
    luisa::vector<size_t> values;
    values.reserve(count);
    for (auto i = size_t{0u}; i < count; i++) {
        values.push_back(i);
    }
    return values;
}

[[nodiscard]] Statistics summarize(luisa::vector<double> samples) noexcept {
    LUISA_ASSERT(!samples.empty(), "No samples to summarize.");
    luisa::sort(samples.begin(), samples.end());
    auto sum = std::accumulate(samples.begin(), samples.end(), 0.0);
    return {samples.front(),
            samples[samples.size() / 2u],
            sum / static_cast<double>(samples.size()),
            samples.back()};
}

[[nodiscard]] bool write_binary_file(const std::filesystem::path &path,
                                     const uint8_t *data, size_t size_bytes) noexcept {
    std::ofstream out{path, std::ios::binary | std::ios::trunc};
    if (!out) { return false; }
    out.write(reinterpret_cast<const char *>(data),
              static_cast<std::streamsize>(size_bytes));
    out.flush();
    out.close();
    return static_cast<bool>(out);
}

/// `"frag_<04d>.bin"` with at least four digits.
[[nodiscard]] std::filesystem::path small_file_path(const std::filesystem::path &dir,
                                                    size_t index) noexcept {
    auto text = std::to_string(index);
    while (text.size() < 4u) { text.insert(text.begin(), '0'); }
    return dir / ("frag_" + text + ".bin");
}

/// `"disk_large_single_ordered"` -> `"large single ordered"`.
[[nodiscard]] luisa::string pattern_label(std::string_view case_name) noexcept {
    auto pos = case_name.find('_');
    if (pos == std::string_view::npos) { pos = 0u; } else { pos += 1u; }
    luisa::string label;
    label.reserve(case_name.size() - pos);
    for (auto c : case_name.substr(pos)) {
        label.push_back(c == '_' ? ' ' : c);
    }
    return label;
}

[[nodiscard]] const char *verify_text(bool enabled, bool verified) noexcept {
    if (!enabled) { return "skip"; }
    return verified ? "ok" : "FAIL";
}

}// namespace

int main(int argc, char *argv[]) {
    luisa::fiber::scheduler fiber_scheduler;

    if (argc < 2) {
        LUISA_INFO("Usage: {} <backend:cuda|dx|hip|vk> [options]", argc > 0 ? argv[0] : "benchmark_dstorage");
        LUISA_INFO("Options: --rounds N --warmup N --large-mb N --staging-mb N --frag-count N "
               "--small-files N --strict-count N --dir PATH --keep-files --no-verify "
               "--batch [--batch-unordered] --csv PATH");
        return 1;
    }

    Options opt;
    for (auto i = 2; i < argc; i++) {
        auto arg = std::string_view{argv[i]};
        if (arg == "--rounds") {
            LUISA_ASSERT(i + 1 < argc, "--rounds needs a value.");
            opt.rounds = parse_positive(argv[++i], "--rounds");
        } else if (arg == "--warmup") {
            LUISA_ASSERT(i + 1 < argc, "--warmup needs a value.");
            // A warmup count of 0 is legal: the first timed sample then becomes
            // the reported `first_ms`.
            opt.warmup = parse_uint(argv[++i], "--warmup", 0u);
        } else if (arg == "--large-mb") {
            LUISA_ASSERT(i + 1 < argc, "--large-mb needs a value.");
            opt.large_mb = parse_positive(argv[++i], "--large-mb");
        } else if (arg == "--staging-mb") {
            LUISA_ASSERT(i + 1 < argc, "--staging-mb needs a value.");
            opt.staging_mb = parse_positive(argv[++i], "--staging-mb");
        } else if (arg == "--frag-count") {
            LUISA_ASSERT(i + 1 < argc, "--frag-count needs a value.");
            opt.frag_count = parse_positive(argv[++i], "--frag-count");
        } else if (arg == "--small-files") {
            LUISA_ASSERT(i + 1 < argc, "--small-files needs a value.");
            opt.small_files = parse_positive(argv[++i], "--small-files");
        } else if (arg == "--strict-count") {
            LUISA_ASSERT(i + 1 < argc, "--strict-count needs a value.");
            opt.strict_count = parse_positive(argv[++i], "--strict-count");
        } else if (arg == "--dir") {
            LUISA_ASSERT(i + 1 < argc, "--dir needs a value.");
            opt.dir = std::filesystem::path{argv[++i]};
        } else if (arg == "--keep-files") {
            opt.keep_files = true;
        } else if (arg == "--no-verify") {
            opt.verify = false;
        } else if (arg == "--batch") {
            opt.batch = true;
        } else if (arg == "--batch-unordered") {
            opt.batch = true;
            opt.batch_unordered = true;
        } else if (arg == "--csv") {
            LUISA_ASSERT(i + 1 < argc, "--csv needs a value.");
            opt.csv_path = argv[++i];
        } else {
            LUISA_ERROR_WITH_LOCATION("Unknown or incomplete option \"{}\".", argv[i]);
            return 1;
        }
    }

    LUISA_ASSERT(opt.large_mb >= kMinLargeMb,
                 "--large-mb must be >= {} to make room for the chunked fragment cases, got {}.",
                 kMinLargeMb, opt.large_mb);
    LUISA_ASSERT(opt.large_mb % 16u == 0u,
                 "--large-mb must be a multiple of 16 (the chunked cases use 16 MiB chunks), got {}.",
                 opt.large_mb);

    // Clamp the request counts. The DirectStorage reference queue holds at most
    // `DSTORAGE_MAX_QUEUE_CAPACITY` (8192) enqueued requests, so a batch of
    // fragments stays at 4096 or below.
    if (opt.frag_count > kMaxFragmentCount) {
        LUISA_WARNING("--frag-count {} exceeds the supported maximum; clamping to {} "
                      "(DirectStorage's native queue capacity is 8192 requests).",
                      opt.frag_count, kMaxFragmentCount);
        opt.frag_count = kMaxFragmentCount;
    }
    if (opt.small_files > kMaxSmallFiles) {
        LUISA_WARNING("--small-files {} exceeds the supported maximum; clamping to {}.",
                      opt.small_files, kMaxSmallFiles);
        opt.small_files = kMaxSmallFiles;
    }
    if (opt.strict_count > kMaxStrictCount) {
        LUISA_WARNING("--strict-count {} exceeds the supported maximum; clamping to {}.",
                      opt.strict_count, kMaxStrictCount);
        opt.strict_count = kMaxStrictCount;
    }

    if (opt.dir.empty()) {
        std::error_code ec;
        auto base = std::filesystem::temp_directory_path(ec);
        if (ec) {
            LUISA_WARNING("Cannot query the temporary directory ({}); using the working directory.",
                          ec.message());
            base = std::filesystem::path{"."};
        }
        opt.dir = base / "luisa_dstorage_bench";
    }

    auto [context, device] = test::create_device(argc, argv);

    auto *ext = device.extension<DStorageExt>();
    if (ext == nullptr) {
        LUISA_ERROR_WITH_LOCATION(
            "Backend \"{}\" does not implement DStorageExt: this benchmark needs "
            "the cuda, dx, hip or vk backend.",
            device.backend_name());
        return 1;
    }

    std::string backend{device.backend_name()};
    if (backend.empty()) { backend = argv[1]; }
    auto supports_gdeflate = ext->supports_compression(DStorageCompression::GDeflate);
    // Both streams must request the same staging size: on DX it is process-global
    // and latched by the first `create_stream()` call.
    auto staging_bytes = opt.staging_mb * kMiB;
    auto large_bytes = opt.large_mb * kMiB;
    if (staging_bytes < kLargeChunk) {
        LUISA_WARNING("--staging-mb {} is smaller than the 16 MiB chunk size: the chunked "
                      "cases are split into {:.1f} staging-sized transfers each, so the "
                      "measured bandwidth reflects the split path.",
                      opt.staging_mb,
                      static_cast<double>(kLargeChunk) / static_cast<double>(staging_bytes));
    }

    LUISA_INFO("===========================================================================================");
    LUISA_INFO("DStorageExt benchmark");
    LUISA_INFO("  {:<18}{}", "backend", backend);
    LUISA_INFO("  {:<18}{} MiB ({} byte(s))", "large_mb", opt.large_mb, large_bytes);
    LUISA_INFO("  {:<18}{} MiB ({} byte(s))", "staging_mb", opt.staging_mb, staging_bytes);
    LUISA_INFO("  {:<18}{}", "frag_count", opt.frag_count);
    LUISA_INFO("  {:<18}{}", "small_files", opt.small_files);
    LUISA_INFO("  {:<18}{}", "strict_count", opt.strict_count);
    LUISA_INFO("  {:<18}{}", "rounds", opt.rounds);
    LUISA_INFO("  {:<18}{}", "warmup", opt.warmup);
    LUISA_INFO("  {:<18}{}", "supports_gdeflate", supports_gdeflate ? "yes" : "no");
    LUISA_INFO("  {:<18}{}", "temp dir", opt.dir.string());
    LUISA_INFO("  {:<18}{}", "verification", opt.verify ? "on" : "off");
    LUISA_INFO("===========================================================================================");

    luisa::vector<CaseResult> results;
    results.reserve(20u);
    auto any_failed = false;

    // All device-side resources (files, pinned ranges, streams, buffers) live in
    // this scope so that they are destroyed before the temporary directory is
    // removed: Windows refuses to delete files that are still open.
    {
        std::error_code ec;
        std::filesystem::create_directories(opt.dir, ec);
        if (ec) {
            LUISA_ERROR_WITH_LOCATION("Cannot create the temporary directory \"{}\": {}",
                                      opt.dir.string(), ec.message());
            return 1;
        }

        // ---- host data ------------------------------------------------------
        // One large buffer for the single-source cases and `small_files` separate
        // 64 KiB buffers for the multi-file cases. Both are filled before any of
        // them is pinned, so `pin_memory` never sees a stale pointer.
        auto max_4k_pages = large_bytes / kFragment4K;
        auto max_64k_blocks = large_bytes / kFragment64K;
        auto frag_4k_count = std::min(opt.frag_count, max_4k_pages);
        auto frag_64k_count = std::min(opt.frag_count, max_64k_blocks);
        auto multi_count = std::min(opt.small_files, max_64k_blocks);
        auto strict_ops_count = std::min(opt.strict_count, max_64k_blocks);
        if (frag_4k_count != opt.frag_count || frag_64k_count != opt.frag_count) {
            LUISA_WARNING("--frag-count {} does not fit the {} MiB backing store; "
                          "4 KiB cases use {} request(s), 64 KiB cases use {}.",
                          opt.frag_count, opt.large_mb, frag_4k_count, frag_64k_count);
        }
        if (multi_count != opt.small_files) {
            LUISA_WARNING("--small-files {} does not fit the {} MiB destination buffer; using {}.",
                          opt.small_files, opt.large_mb, multi_count);
        }
        if (strict_ops_count != opt.strict_count) {
            LUISA_WARNING("--strict-count {} does not fit the {} MiB destination buffer; using {}.",
                          opt.strict_count, opt.large_mb, strict_ops_count);
        }

        luisa::vector<uint8_t> host_large(large_bytes);
        fill_pattern(host_large.data(), host_large.size(), 0u);

        luisa::vector<luisa::vector<uint8_t>> host_small_bufs;
        host_small_bufs.resize(multi_count);
        for (auto k = size_t{0u}; k < multi_count; k++) {
            auto &buffer = host_small_bufs[k];
            buffer.resize(kFragment64K);
            // `k + 1` keeps every small buffer's pattern distinct from the big
            // one (salt 0) and from every other small buffer.
            fill_pattern(buffer.data(), buffer.size(), k + 1u);
        }

        luisa::vector<uint8_t> verify_buf;
        if (opt.verify) { verify_buf.resize(large_bytes, kSentinel); }

        // ---- backing files --------------------------------------------------
        Clock io_clock;
        io_clock.tic();
        auto large_path = opt.dir / "large_data.bin";
        if (!write_binary_file(large_path, host_large.data(), host_large.size())) {
            LUISA_ERROR_WITH_LOCATION("Cannot write the backing file \"{}\".", large_path.string());
            return 1;
        }
        for (auto k = size_t{0u}; k < multi_count; k++) {
            auto path = small_file_path(opt.dir, k);
            if (!write_binary_file(path, host_small_bufs[k].data(), host_small_bufs[k].size())) {
                LUISA_ERROR_WITH_LOCATION("Cannot write the backing file \"{}\".", path.string());
                return 1;
            }
        }
        LUISA_INFO("Wrote {} MiB of test data to \"{}\" in {:.1f} ms.",
                   (large_bytes + multi_count * kFragment64K) / kMiB,
                   opt.dir.string(), io_clock.toc());

        // ---- streams --------------------------------------------------------
        Stream file_stream = ext->create_stream(
            DStorageStreamOption{DStorageStreamSource::FileSource, staging_bytes});
        Stream mem_stream = ext->create_stream(
            DStorageStreamOption{DStorageStreamSource::MemorySource, staging_bytes});
        if (!file_stream || !mem_stream) {
            LUISA_ERROR_WITH_LOCATION("Failed to create the DirectStorage streams.");
            return 1;
        }
        auto compute_stream = device.create_stream(StreamTag::COMPUTE);

        // ---- direct-storage handles ----------------------------------------
        auto disk_large_file = ext->open_file(large_path.string());
        if (!disk_large_file) {
            LUISA_ERROR_WITH_LOCATION("Cannot open \"{}\" through DStorageExt.", large_path.string());
            return 1;
        }
        auto host_large_pinned = ext->pin_memory(host_large.data(), host_large.size());
        if (!host_large_pinned) {
            LUISA_ERROR_WITH_LOCATION("Cannot pin the {} byte large host buffer.", host_large.size());
            return 1;
        }

        luisa::vector<DStorageFile> disk_small_files;
        disk_small_files.reserve(multi_count);
        for (auto k = size_t{0u}; k < multi_count; k++) {
            auto path = small_file_path(opt.dir, k);
            auto file = ext->open_file(path.string());
            if (!file) {
                LUISA_ERROR_WITH_LOCATION("Cannot open \"{}\" through DStorageExt.", path.string());
                return 1;
            }
            disk_small_files.emplace_back(std::move(file));
        }

        luisa::vector<DStorageFile> host_small_pinned;
        host_small_pinned.reserve(multi_count);
        for (auto k = size_t{0u}; k < multi_count; k++) {
            auto pinned = ext->pin_memory(host_small_bufs[k].data(), host_small_bufs[k].size());
            if (!pinned) {
                LUISA_ERROR_WITH_LOCATION("Cannot pin the {} byte small host buffer {}.", kFragment64K, k);
                return 1;
            }
            host_small_pinned.emplace_back(std::move(pinned));
        }

        // One reusable destination for every case: the largest case writes
        // `large_bytes`, everything else only a prefix of it.
        auto dst_buf = device.create_buffer<uint8_t>(large_bytes);

        // One spec per pattern; every pattern is replayed twice (disk, then pinned
        // host memory) by the loop that materialises the case list below.
        struct PatternSpec {
            const char *disk_name;
            const char *host_name;
            luisa::vector<ReadOp> ops;
            size_t total_bytes{0u};
            size_t request_bytes{0u};
            bool multi{false};
            bool strict{false};
        };

        luisa::vector<PatternSpec> patterns;
        patterns.reserve(10u);
        auto add_pattern = [&patterns](const char *disk_name, const char *host_name,
                                       luisa::vector<ReadOp> ops,
                                       bool multi, bool strict) {
            auto total_bytes = size_t{0u};
            auto request_bytes = size_t{0u};
            for (auto const &op : ops) {
                total_bytes = std::max(total_bytes, op.dst_offset + op.size);
                request_bytes = std::max(request_bytes, op.size);
            }
            PatternSpec spec;
            spec.disk_name = disk_name;
            spec.host_name = host_name;
            spec.ops = std::move(ops);
            spec.total_bytes = total_bytes;
            spec.request_bytes = request_bytes;
            spec.multi = multi;
            spec.strict = strict;
            patterns.emplace_back(std::move(spec));
        };

        // 1. one whole-file request
        {
            luisa::vector<ReadOp> ops;
            ops.emplace_back(ReadOp{0u, 0u, 0u, large_bytes});
            add_pattern("disk_large_single_ordered", "host_large_single_ordered",
                        std::move(ops), false, false);
        }
        // 2. 16 MiB chunks in order
        {
            auto chunk_count = large_bytes / kLargeChunk;
            luisa::vector<ReadOp> ops;
            ops.reserve(chunk_count);
            for (auto i = size_t{0u}; i < chunk_count; i++) {
                ops.emplace_back(ReadOp{0u, i * kLargeChunk, i * kLargeChunk, kLargeChunk});
            }
            add_pattern("disk_large_chunked_ordered", "host_large_chunked_ordered",
                        std::move(ops), false, false);
        }
        // 3. 16 MiB chunks with a shuffled source order
        {
            auto chunk_count = large_bytes / kLargeChunk;
            auto perm = iota_vector(chunk_count);
            deterministic_shuffle(perm, 0x123456789abcdef0ull);
            luisa::vector<ReadOp> ops;
            ops.reserve(chunk_count);
            for (auto i = size_t{0u}; i < chunk_count; i++) {
                ops.emplace_back(ReadOp{0u, perm[i] * kLargeChunk, i * kLargeChunk, kLargeChunk});
            }
            add_pattern("disk_large_chunked_unordered", "host_large_chunked_unordered",
                        std::move(ops), false, false);
        }
        // 4. back-to-back 4 KiB fragments
        {
            luisa::vector<ReadOp> ops;
            ops.reserve(frag_4k_count);
            for (auto i = size_t{0u}; i < frag_4k_count; i++) {
                ops.emplace_back(ReadOp{0u, i * kFragment4K, i * kFragment4K, kFragment4K});
            }
            add_pattern("disk_frag_4k_ordered", "host_frag_4k_ordered",
                        std::move(ops), false, false);
        }
        // 5. 4 KiB fragments scattered over the whole backing store
        {
            auto pages = iota_vector(max_4k_pages);
            deterministic_shuffle(pages, 0x4096cafeull);
            luisa::vector<ReadOp> ops;
            ops.reserve(frag_4k_count);
            for (auto i = size_t{0u}; i < frag_4k_count; i++) {
                ops.emplace_back(ReadOp{0u, pages[i] * kFragment4K, i * kFragment4K, kFragment4K});
            }
            add_pattern("disk_frag_4k_unordered", "host_frag_4k_unordered",
                        std::move(ops), false, false);
        }
        // 6. back-to-back 64 KiB fragments
        {
            luisa::vector<ReadOp> ops;
            ops.reserve(frag_64k_count);
            for (auto i = size_t{0u}; i < frag_64k_count; i++) {
                ops.emplace_back(ReadOp{0u, i * kFragment64K, i * kFragment64K, kFragment64K});
            }
            add_pattern("disk_frag_64k_ordered", "host_frag_64k_ordered",
                        std::move(ops), false, false);
        }
        // 7. 64 KiB fragments scattered over the whole backing store
        {
            auto blocks = iota_vector(max_64k_blocks);
            deterministic_shuffle(blocks, 0x6400beefull);
            luisa::vector<ReadOp> ops;
            ops.reserve(frag_64k_count);
            for (auto i = size_t{0u}; i < frag_64k_count; i++) {
                ops.emplace_back(ReadOp{0u, blocks[i] * kFragment64K, i * kFragment64K, kFragment64K});
            }
            add_pattern("disk_frag_64k_unordered", "host_frag_64k_unordered",
                        std::move(ops), false, false);
        }
        // 8. one 64 KiB request per file, in file order
        {
            luisa::vector<ReadOp> ops;
            ops.reserve(multi_count);
            for (auto i = size_t{0u}; i < multi_count; i++) {
                ops.emplace_back(ReadOp{i, 0u, i * kFragment64K, kFragment64K});
            }
            add_pattern("disk_multifile_64k_ordered", "host_multibuf_64k_ordered",
                        std::move(ops), true, false);
        }
        // 9. one 64 KiB request per file, in shuffled file order
        {
            auto perm = iota_vector(multi_count);
            deterministic_shuffle(perm, 0x5a11f11eull);
            luisa::vector<ReadOp> ops;
            ops.reserve(multi_count);
            for (auto i = size_t{0u}; i < multi_count; i++) {
                ops.emplace_back(ReadOp{perm[i], 0u, i * kFragment64K, kFragment64K});
            }
            add_pattern("disk_multifile_64k_unordered", "host_multibuf_64k_unordered",
                        std::move(ops), true, false);
        }
        // 10. one 64 KiB request per submission, synchronizing in between
        {
            luisa::vector<ReadOp> ops;
            ops.reserve(strict_ops_count);
            for (auto i = size_t{0u}; i < strict_ops_count; i++) {
                ops.emplace_back(ReadOp{0u, i * kFragment64K, i * kFragment64K, kFragment64K});
            }
            add_pattern("disk_frag_64k_strict_ordered", "host_frag_64k_strict_ordered",
                        std::move(ops), false, true);
        }

        // The ten disk -> GPU cases first, then the very same ten from pinned host
        // memory, so the table reads as a list of A/B pairs.
        luisa::vector<Case> cases;
        cases.reserve(20u);
        auto make_cases = [&cases, &patterns](CaseSource source) {
            for (auto const &spec : patterns) {
                Case c;
                c.name = luisa::string{source == CaseSource::Disk ? spec.disk_name : spec.host_name};
                c.pattern = pattern_label(source == CaseSource::Disk ? spec.disk_name
                                                                     : spec.host_name);
                c.source = source;
                c.ops = spec.ops;
                c.total_bytes = spec.total_bytes;
                c.request_bytes = spec.request_bytes;
                c.multi = spec.multi;
                c.strict = spec.strict;
                cases.emplace_back(std::move(c));
            }
        };
        make_cases(CaseSource::Disk);
        make_cases(CaseSource::Host);

        LUISA_ASSERT(cases.size() == 20u, "Expected 20 benchmark cases, built {}.", cases.size());

        // ---- command construction -------------------------------------------
        // `file_index == 0` addresses the big file/buffer; the multi-file cases
        // address the per-file 64 KiB handles instead.
        auto source_of = [&](const Case &c, const ReadOp &op) -> const DStorageFile & {
            if (c.source == CaseSource::Disk) {
                return c.multi ? disk_small_files[op.file_index] : disk_large_file;
            }
            return c.multi ? host_small_pinned[op.file_index] : host_large_pinned;
        };
        auto stream_of = [&](const Case &c) -> Stream & {
            return c.source == CaseSource::Disk ? file_stream : mem_stream;
        };
        auto append_command = [&](CommandList &list, const Case &c, const ReadOp &op) noexcept {
            list << source_of(c, op)
                        .view(op.src_offset, op.size)
                        .copy_to(dst_buf.view(op.dst_offset, op.size));
        };
    auto append_batch_entry = [&](DStorageReadBatchBuilder &builder,
                                  const Case &c, const ReadOp &op) noexcept {
        builder.add(source_of(c, op).view(op.src_offset, op.size),
                    dst_buf.view(op.dst_offset, op.size));
    };
    auto build_batched = [&](const Case &c) {
        CommandList list;
        if (opt.batch) {
            // The phase-1 batched path: one command for the whole case, so the
            // per-request command allocation and the per-request virtual dispatch
            // disappear from the recording cost.
            DStorageReadBatchBuilder builder;
            builder.reserve(c.ops.size());
            builder.set_unordered(opt.batch_unordered);
            builder.set_tag(1u);
            for (auto const &op : c.ops) { append_batch_entry(builder, c, op); }
            list << builder.build();
            return list;
        }
        list.reserve(c.ops.size(), 0u);
        for (auto const &op : c.ops) { append_command(list, c, op); }
        return list;
    };
        auto build_strict = [&](const Case &c) {
            luisa::vector<CommandList> lists;
            lists.reserve(c.ops.size());
            for (auto const &op : c.ops) {
                CommandList list;
                list.reserve(1u, 0u);
                append_command(list, c, op);
                lists.emplace_back(std::move(list));
            }
            return lists;
        };
        // Recording happens before `tic()`: only submission + execution is timed.
        auto run_timed = [&](const Case &c) {
            auto &stream = stream_of(c);
            if (c.strict) {
                auto lists = build_strict(c);
                Clock clock;
                clock.tic();
                for (auto &list : lists) { stream << list.commit() << synchronize(); }
                return clock.toc();
            }
            auto list = build_batched(c);
            Clock clock;
            clock.tic();
            stream << list.commit() << synchronize();
            return clock.toc();
        };
        auto run_once = [&](const Case &c) noexcept {
            auto &stream = stream_of(c);
            if (c.strict) {
                auto lists = build_strict(c);
                for (auto &list : lists) { stream << list.commit() << synchronize(); }
            } else {
                auto list = build_batched(c);
                stream << list.commit() << synchronize();
            }
        };
        // Replay the case once onto a sentinel-filled destination and compare the
        // readback with the host-side source bytes.
        auto verify_case = [&](const Case &c) noexcept {
            auto total_bytes = c.total_bytes;
            std::memset(verify_buf.data(), kSentinel, total_bytes);
            compute_stream << dst_buf.view(0u, total_bytes)
                                  .copy_from(luisa::span{verify_buf.data(), total_bytes})
                          << synchronize();
            run_once(c);
            compute_stream << dst_buf.view(0u, total_bytes)
                                  .copy_to(luisa::span{verify_buf.data(), total_bytes})
                          << synchronize();
            for (auto i = size_t{0u}; i < c.ops.size(); i++) {
                auto const &op = c.ops[i];
                auto *expected = c.multi
                                     ? host_small_bufs[op.file_index].data() + op.src_offset
                                     : host_large.data() + op.src_offset;
                auto *got = verify_buf.data() + op.dst_offset;
                if (std::memcmp(got, expected, op.size) == 0) { continue; }
                auto at = size_t{0u};
                while (at < op.size && got[at] == expected[at]) { at++; }
                LUISA_WARNING("verification FAILED for \"{}\": request {} (source {}, "
                              "destination offset {}, size {}), first mismatch at byte {}: "
                              "expected 0x{:02x}, got 0x{:02x}.",
                              c.name.c_str(), i, op.file_index, op.dst_offset, op.size, at,
                              static_cast<uint32_t>(expected[at < op.size ? at : op.size - 1u]),
                              static_cast<uint32_t>(got[at < op.size ? at : op.size - 1u]));
                return false;
            }
            return true;
        };

        // ---- run -------------------------------------------------------------
        luisa::string rule;
        rule.reserve(155u);
        for (auto i = 0u; i < 155u; i++) { rule.push_back('-'); }
        LUISA_INFO("{:<30}|{:<6}|{:<26}|{:>6}|{:>10}|{:>9}|{:>10}|{:>10}|{:>10}|{:>10}|{:>10}|{:>10}|{:>12}|{:>7}",
                   "Case", "Source", "Pattern", "Reqs", "ReqSize", "TotalMiB",
                   "First(ms)", "Min(ms)", "Med(ms)", "Mean(ms)", "Max(ms)",
                   "Med(GB/s)", "Req/s", "Verify");
        LUISA_INFO("{}", rule.c_str());

        for (auto const &c : cases) {
            auto first_ms = 0.0;
            auto first_recorded = false;
            for (auto w = size_t{0u}; w < opt.warmup; w++) {
                auto ms = run_timed(c);
                if (!first_recorded) {
                    first_ms = ms;
                    first_recorded = true;
                }
            }
            luisa::vector<double> samples;
            samples.reserve(opt.rounds);
            for (auto r = size_t{0u}; r < opt.rounds; r++) {
                auto ms = run_timed(c);
                if (!first_recorded) {
                    first_ms = ms;
                    first_recorded = true;
                }
                samples.push_back(ms);
            }
            auto stats = summarize(std::move(samples));
            auto verified = opt.verify ? verify_case(c) : true;
            any_failed = any_failed || !verified;

            CaseResult result;
            result.name = c.name;
            result.source = luisa::string{c.source == CaseSource::Disk ? "disk" : "host"};
            result.pattern = c.pattern;
            result.requests = c.ops.size();
            result.request_bytes = c.request_bytes;
            result.total_bytes = c.total_bytes;
            result.first_ms = first_ms;
            result.min_ms = stats.min;
            result.median_ms = stats.median;
            result.mean_ms = stats.mean;
            result.max_ms = stats.max;
            // Decimal GB/s: bytes / nanoseconds, and 1 ms == 1e6 ns.
            result.gbps = stats.median > 0.0
                              ? static_cast<double>(c.total_bytes) / (stats.median * 1e6)
                              : 0.0;
            result.requests_per_s = stats.median > 0.0
                                        ? static_cast<double>(c.ops.size()) / (stats.median * 1e-3)
                                        : 0.0;
            result.verified = verified;

            LUISA_INFO("{:<30}|{:<6}|{:<26}|{:>6}|{:>10}|{:>9.3f}|{:>10.3f}|{:>10.3f}|{:>10.3f}|{:>10.3f}|{:>10.3f}|{:>10.2f}|{:>12.1f}|{:>7}",
                       result.name.c_str(), result.source.c_str(), result.pattern.c_str(),
                       result.requests, result.request_bytes,
                       static_cast<double>(result.total_bytes) / static_cast<double>(kMiB),
                       result.first_ms, result.min_ms, result.median_ms,
                       result.mean_ms, result.max_ms, result.gbps, result.requests_per_s,
                       verify_text(opt.verify, result.verified));
            results.emplace_back(std::move(result));
        }
        LUISA_INFO("{}", rule.c_str());
    }// <- DStorageFile / Stream / pin handles die here, before the files are removed

    // ---- CSV -------------------------------------------------------------
    if (!opt.csv_path.empty()) {
        std::ofstream csv{opt.csv_path, std::ios::out | std::ios::trunc};
        if (!csv) {
            LUISA_WARNING("Cannot open the CSV file \"{}\" for writing; skipping CSV output.",
                          opt.csv_path);
        } else {
            csv << "backend,case,source,pattern,requests,req_bytes,total_bytes,"
                   "first_ms,min_ms,median_ms,mean_ms,max_ms,median_gbps,req_per_s,verified\n";
            for (auto const &r : results) {
                csv << backend << ',' << r.name << ',' << r.source << ',' << r.pattern << ','
                    << r.requests << ',' << r.request_bytes << ',' << r.total_bytes << ','
                    << std::fixed << std::setprecision(6)
                    << r.first_ms << ',' << r.min_ms << ',' << r.median_ms << ','
                    << r.mean_ms << ',' << r.max_ms << ','
                    << std::setprecision(3) << r.gbps << ','
                    << std::setprecision(1) << r.requests_per_s << ','
                    << (r.verified ? "true" : "false") << '\n';
            }
            csv.flush();
            LUISA_INFO("Wrote {} row(s) to the CSV file \"{}\".", results.size(), opt.csv_path);
        }
    }

    // ---- cleanup ---------------------------------------------------------
    if (opt.keep_files) {
        LUISA_INFO("Keeping the temporary directory \"{}\" (--keep-files).", opt.dir.string());
    } else {
        std::error_code ec;
        std::filesystem::remove_all(opt.dir, ec);
        if (ec) {
            LUISA_WARNING("Cannot remove the temporary directory \"{}\": {}",
                          opt.dir.string(), ec.message());
        } else {
            LUISA_INFO("Removed the temporary directory \"{}\".", opt.dir.string());
        }
    }

    if (any_failed) {
        LUISA_WARNING("DStorage benchmark verification FAILED: at least one case did not "
                      "reproduce its source data (see the warnings above).");
        return 1;
    }
    LUISA_INFO("DStorage benchmark finished: {} case(s) measured{}.", results.size(),
               opt.verify ? ", all verified" : ", verification skipped");
    return 0;
}
