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
// Download workloads (opt-in, phase 06)
// --------------------------------------
// `--direction download|both` adds device -> host workloads that reuse the very
// same deterministic device data as the upload cases (a `Buffer<uint8_t>` filled
// from the host pattern).  The upload cases (their names, operations and
// verification) are unchanged, and the default run is upload-only, so the
// archived pre-06 upload CSVs stay directly comparable.
//
//   dl_file_fixed_whole       one whole device range -> a fixed file view
//   dl_file_chunked_ordered   16 MiB chunks -> fixed file offsets
//   dl_file_fixed_strict      one 64 KiB request per submit + synchronize()
//   dl_file_grow_whole        whole device range grows a zero-length file
//   dl_file_grow_gap          positioned grow past EOF: prefix preserved,
//                             reserved gap zero, data exact, tail untouched
//   dl_file_append            4 append reservations + receipts, then the file
//   dl_host_owned             whole device range -> backend-owned Download memory
//   dl_host_raw               whole device range -> caller-owned raw host bytes
//
// Every workload is checked byte for byte after the run, including the bytes it
// must *not* touch: the fixed-file workloads pre-fill the file with a 0xA5
// sentinel and require the prefix/suffix guard to survive, the growing workloads
// require the untouched prefix and the zero-filled reservation gap, and the host
// workloads keep a sentinel tail past the destination range.  The append case
// additionally checks the receipt offsets/states and the committed size.
//
// Timing truthfulness
// -------------------
//   * `first/min/median/mean/max` are end-to-end (`submit + execute + wait`) of
//     one submitted batch, or of one request plus `synchronize()` for the strict
//     workload, exactly like the upload cases.  Command recording is outside the
//     measured interval.
// * `setup_ms` (destination creation, sentinel fill, command recording) and
// `verify_ms` (the byte-exact verification pass) are *separate* columns.
//   `setup_ms == -1` marks the legacy upload rows, whose setup is not timed.
//   * The public extension contract exposes no per-stage GPU-copy / file-I/O
//     timing, so this benchmark never reports one.  The reports that do exist are
//     exported as values, never as fabricated timings:
//       - `query_stream_info()`: direction, native registration and the effective
//         ring/chunk/budget/queue geometry of the stream;
//       - `query_queue_status()`: one *final* backlog snapshot per case, sampled
//         after the last timed round (pending requests / available slots / pending
//         bytes), i.e. the state a caller observes when it stops submitting;
//       - `query_file_info()`: the per-file route the backend selected.  It is read
//         only for a real disk-file source/destination, and it is a *per-file
//         backend report*, not a per-stream report: a stream that was asked for a
//         forced mode can still serve one file through another route, and this
//         contract has no "per-stream forced route" getter at all.  The requested
//         mode therefore has its own columns, and a pinned/owned host row is
//         explicitly `n/a` - a host range is not a file and is never passed to
//         `query_file_info()`.
//
// CSV
// ---
// A default (upload-only, legacy upload mode, no labels) run writes exactly the
// historical 15-column CSV, so `pre06_{dx,vk,cuda}_upload.csv` can be diffed
// against a new run directly.  A run that includes download workloads, a
// non-legacy upload mode or an explicit `--machine/--driver/--filesystem/
// --route-label` label appends the metadata columns described in the header of
// the CSV itself: the *requested* stream route, the per-file backend report, the
// stream geometry, the final queue status and the free-form labels.  In such a
// run `verified` reads `skip` when `--no-verify` was given, while the legacy
// layout keeps its historical `true`.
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
//   --batch           record one DStorageReadBatchCommand per case
//   --batch-unordered same, flagged UnorderedDestinations
//   --direction D     upload | download | both                (default: upload)
//   --download        alias of --direction both
//   --upload-mode M   legacy | host-staged   upload file route (default: legacy)
//   --download-file-io M  auto | host-staged  download file route (default: auto);
//                         `native` is refused with exit code 1 because no backend reports
//                         `DStorageCapabilities::supports_native_file_download`
//   --download-guard-mb N trailing guard bytes of the host workloads (default: 4)
//   --machine LABEL   free-form machine label recorded in the CSV (default: "")
//   --driver LABEL    free-form driver/OS label recorded in the CSV (default: "")
//   --filesystem LABEL free-form filesystem label (default: "")
//   --route-label L   free-form route label, e.g. "local-nvme" (default: "")
//
// Examples:
//   xmake run benchmark_dstorage dx
//   xmake run benchmark_dstorage vk --rounds 10 --frag-count 2048 --csv dst.csv
//   xmake run benchmark_dstorage cuda --large-mb 512 --staging-mb 32
//   xmake run benchmark_dstorage dx --direction both --csv dst_dl.csv
//   xmake run benchmark_dstorage vk --direction download --download-file-io host-staged
//   xmake run benchmark_dstorage dx --upload-mode legacy --machine ryzen9 --driver "536.99"

#include "ut/ut.hpp"// boost.ut cfg used by test_device.h
#include "test_device.h"

#include <luisa/backends/ext/dstorage_ext.hpp>
#include <luisa/core/clock.h>
#include <luisa/core/fiber.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/algorithm.h>
#include <luisa/core/stl/format.h>
#include <luisa/core/stl/optional.h>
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
#include <limits>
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
/// Default trailing guard of the raw/owned host download destinations.
constexpr size_t kDefaultDownloadGuardMb = 4u;
/// Trailing guard of the fixed-file download workloads: bytes *after* the view a
/// fixed write must never touch.  (The prefix side of a fixed write is guarded by
/// the sentinel the whole file is pre-filled with, not by a separate constant.)
constexpr size_t kFileGuard = 4096u;
/// Size of the hole the positioned grow reserves past EOF; it has to read as zeros.
constexpr size_t kGapBytes = 64ull * 1024ull;
/// Existing prefix of the positioned-grow file, which the grow must preserve.
constexpr size_t kGapPrefixBytes = 64ull * 1024ull;

/// Transfer direction selected on the command line.
enum class Direction : uint8_t {
    Upload,
    Download,
    Both
};

/// Upload file route (`DStorageUploadFileIOMode`).
enum class UploadMode : uint8_t {
    Legacy,
    HostStaged
};

/// Download file route (`DStorageFileIOMode`).
enum class DownloadFileIOModeSelect : uint8_t {
    Auto,
    HostStaged
};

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
    /// ---- phase 06: download / route selection --------------------------
    Direction direction{Direction::Upload};
    UploadMode upload_mode{UploadMode::Legacy};
    DownloadFileIOModeSelect download_file_io{DownloadFileIOModeSelect::Auto};
    size_t download_guard_mb{kDefaultDownloadGuardMb};
    /// Free-form environment labels recorded in the extended CSV.  They are
    /// deliberately *caller supplied*: the benchmark never guesses a machine,
    /// driver or filesystem name, so a recording is only as specific as the
    /// command line that produced it.
    std::string machine{};
    std::string driver{};
    std::string filesystem{};
    std::string route_label{};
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
    // ---- extended (phase 06) CSV metadata -------------------------------
    // Every value below is a *report*, never an estimate: the route fields come
    // from `DStorageExt::query_file_info()` / `query_stream_info()`, the geometry
    // fields from the capability/stream report, and the two timings are measured
    // around the phases they name.
    luisa::string direction{"upload"};   // upload | download
    luisa::string destination{"device-buffer"};// device-buffer | file-fixed | file-grow | file-append | host-owned | host-raw
    luisa::string file_mode{"read"};     // read | fixed | grow | append | host
    luisa::string host_mode{"none"};     // none | pinned | owned | raw
    luisa::string stream_type{"Upload"}; // Upload | Download (or "not reported")
    /// Route the *stream was asked for* on the command line.  Kept next to the
    /// per-file report below so the two are never confused: a backend may select a
    /// different route per file, and the public contract exposes no per-stream
    /// "forced route" getter at all.
    luisa::string requested_upload_mode{"Legacy"};
    luisa::string requested_download_mode{"Auto"};
    /// **Per-file/backend report** from `query_file_info()`, i.e. the route the
    /// backend selected for that `DStorageFile`.  `n/a` when the case has no file
    /// handle at all (a pinned/owned host source or destination): there is no file
    /// route to report, and probing a pinned handle would invent one.
    luisa::string selected_upload_mode{"n/a"};
    luisa::string selected_download_mode{"n/a"};
    bool hardware_direct_upload{false};
    bool hardware_direct_download{false};
    bool native_download_stream{false};
    bool native_upload_stream{false};
    size_t ul_staging_bytes{0u};
    uint32_t dl_ring_slots{0u};
    uint32_t dl_queue_capacity{0u};
    size_t dl_chunk_bytes{0u};
    size_t dl_staging_bytes{0u};
    uint32_t io_threads{0u};
    size_t committed_bytes{0u};
    size_t reserved_bytes{0u};
    bool growth_failed{false};
    bool route_limited{false};
    size_t upload_offset_alignment{1u};
    size_t download_offset_alignment{1u};
    size_t download_size_alignment{1u};
    /// Snapshot of `DStorageExt::query_queue_status()` taken right after the last
    /// timed round of the case, i.e. the backlog a caller observes when it stops
    /// submitting.  `available_slots == 0xffffffffu` is the public "unbounded"
    /// sentinel of a backend without a native queue.  These are values, not
    /// durations: the contract exposes no per-stage timing.
    uint32_t final_pending_requests{0u};
    uint32_t final_available_slots{0xffffffffu};
    uint64_t final_pending_bytes{0u};
    /// Destination creation + sentinel fill + command recording (outside the
    /// measured transfer interval).  -1 means "not measured" (legacy upload
    /// cases predate the separate setup timer).
    double setup_ms{-1.0};
    /// The byte-exact verification pass that follows the timed rounds.
    double verify_ms{0.0};
    luisa::string note{};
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

/// Read a whole file into `out`.  Returns false when the file cannot be opened or
/// read completely; `out` then holds whatever could be read.
[[nodiscard]] bool read_binary_file(const std::filesystem::path &path,
                                    luisa::vector<uint8_t> &out) noexcept {
    std::ifstream in{path, std::ios::binary};
    if (!in) { return false; }
    in.seekg(0, std::ios::end);
    auto size = in.tellg();
    if (size < 0) { return false; }
    out.resize(static_cast<size_t>(size));
    in.seekg(0, std::ios::beg);
    if (!out.empty()) {
        in.read(reinterpret_cast<char *>(out.data()),
                static_cast<std::streamsize>(out.size()));
    }
    return static_cast<bool>(in) || in.eof();
}

/// Physical size of an existing file (`SIZE_MAX` when it cannot be queried).
[[nodiscard]] size_t file_size_or_max(const std::filesystem::path &path) noexcept {
    std::error_code ec;
    auto size = std::filesystem::file_size(path, ec);
    return ec ? std::numeric_limits<size_t>::max() : static_cast<size_t>(size);
}

/// First mismatching byte of two ranges, or `size` when they are equal.
[[nodiscard]] size_t first_mismatch(luisa::span<const uint8_t> got,
                                    luisa::span<const uint8_t> want) noexcept {
    auto common = std::min(got.size(), want.size());
    auto at = size_t{0u};
    while (at < common && got[at] == want[at]) { at++; }
    return at;
}

/// Report a byte-range mismatch with its first offset.  Returns false so a caller
/// can `return report_mismatch(...)`.
[[nodiscard]] bool report_mismatch(luisa::string_view what, luisa::string_view case_name,
                                   luisa::span<const uint8_t> got,
                                   luisa::span<const uint8_t> want) noexcept {
    if (got.size() != want.size()) {
        LUISA_WARNING("verification FAILED for \"{}\" ({}): {} byte(s), expected {}.",
                      case_name, what, got.size(), want.size());
        return false;
    }
    auto at = first_mismatch(got, want);
    if (at == got.size()) { return true; }
    LUISA_WARNING("verification FAILED for \"{}\" ({}): first mismatch at byte {} of {} "
                  "(expected 0x{:02x}, got 0x{:02x}).",
                  case_name, what, at, got.size(),
                  static_cast<uint32_t>(want[at]), static_cast<uint32_t>(got[at]));
    return false;
}

/// True when every byte of `range` is `value`.
[[nodiscard]] bool all_bytes_are(luisa::span<const uint8_t> range, uint8_t value) noexcept {
    for (auto byte : range) {
        if (byte != value) { return false; }
    }
    return true;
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

/// The *current* value of a command-line selection, so an option diagnostic can
/// report what was really kept instead of assuming the default is still active.
[[nodiscard]] const char *direction_name(Direction direction) noexcept {
    switch (direction) {
        case Direction::Upload: return "upload";
        case Direction::Download: return "download";
        case Direction::Both: return "both";
    }
    return "upload";
}

[[nodiscard]] const char *upload_mode_name(UploadMode mode) noexcept {
    return mode == UploadMode::HostStaged ? "host-staged" : "legacy";
}

[[nodiscard]] const char *download_file_io_select_name(DownloadFileIOModeSelect mode) noexcept {
    return mode == DownloadFileIOModeSelect::HostStaged ? "host-staged" : "auto";
}

}// namespace

int main(int argc, char *argv[]) {
    luisa::fiber::scheduler fiber_scheduler;

    if (argc < 2) {
        LUISA_INFO("Usage: {} <backend:cuda|dx|vk> [options]", argc > 0 ? argv[0] : "benchmark_dstorage");
        LUISA_INFO("Options: --rounds N --warmup N --large-mb N --staging-mb N --frag-count N "
                   "--small-files N --strict-count N --dir PATH --keep-files --no-verify "
                   "--batch [--batch-unordered] --csv PATH --direction upload|download|both "
                   "--download --upload-mode legacy|host-staged "
                   "--download-file-io auto|host-staged --download-guard-mb N "
                   "--machine LABEL --driver LABEL --filesystem LABEL --route-label LABEL");
        return 1;
    }

    Options opt;
    auto parse_direction = [](std::string_view text) noexcept -> luisa::optional<Direction> {
        if (text == "upload") { return Direction::Upload; }
        if (text == "download") { return Direction::Download; }
        if (text == "both") { return Direction::Both; }
        return luisa::nullopt;
    };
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
        } else if (arg == "--direction") {
            if (i + 1 >= argc) {
                LUISA_WARNING("--direction needs a value (upload|download|both); "
                              "keeping \"{}\".",
                              direction_name(opt.direction));
                continue;
            }
            auto value = std::string_view{argv[++i]};
            if (auto parsed = parse_direction(value)) {
                opt.direction = *parsed;
            } else {
                LUISA_WARNING("Unknown --direction \"{}\" (expected upload|download|both); "
                              "keeping \"{}\".",
                              value, direction_name(opt.direction));
            }
        } else if (arg == "--download") {
            // Convenience alias: the download workloads are always opt-in, so the
            // legacy upload run stays byte-for-byte the same.
            if (opt.direction != Direction::Download) { opt.direction = Direction::Both; }
        } else if (arg == "--upload-mode") {
            if (i + 1 >= argc) {
                LUISA_WARNING("--upload-mode needs a value (legacy|host-staged); "
                              "keeping \"{}\".",
                              upload_mode_name(opt.upload_mode));
                continue;
            }
            auto value = std::string_view{argv[++i]};
            if (value == "legacy") {
                opt.upload_mode = UploadMode::Legacy;
            } else if (value == "host-staged") {
                opt.upload_mode = UploadMode::HostStaged;
            } else {
                LUISA_WARNING("Unknown --upload-mode \"{}\" (expected legacy|host-staged); "
                              "keeping \"{}\".",
                              value, upload_mode_name(opt.upload_mode));
            }
        } else if (arg == "--download-file-io") {
            if (i + 1 >= argc) {
                LUISA_WARNING("--download-file-io needs a value (auto|host-staged); "
                              "keeping \"{}\".",
                              download_file_io_select_name(opt.download_file_io));
                continue;
            }
            auto value = std::string_view{argv[++i]};
            if (value == "auto") {
                opt.download_file_io = DownloadFileIOModeSelect::Auto;
            } else if (value == "host-staged") {
                opt.download_file_io = DownloadFileIOModeSelect::HostStaged;
            } else if (value == "native") {
                // No backend of this SDK reports
                // `DStorageCapabilities::supports_native_file_download`, so a stream
                // that forces `DStorageFileIOMode::Native` is rejected fail-closed by
                // `create_stream()`.  A benchmark that asked for a route nothing can
                // serve is a broken configuration, not a measurement: fail the run
                // instead of silently measuring `Auto` under a `native` label.
                LUISA_WARNING("--download-file-io native cannot be measured: no backend "
                              "of this SDK reports "
                              "DStorageCapabilities::supports_native_file_download, so the "
                              "forced Native download stream would be rejected by "
                              "create_stream(). Use auto or host-staged.");
                return 1;
            } else {
                LUISA_WARNING("Unknown --download-file-io \"{}\" (expected auto|host-staged); "
                              "keeping \"{}\".",
                              value, download_file_io_select_name(opt.download_file_io));
            }
        } else if (arg == "--download-guard-mb") {
            LUISA_ASSERT(i + 1 < argc, "--download-guard-mb needs a value.");
            opt.download_guard_mb = parse_uint(argv[++i], "--download-guard-mb", 0u);
        } else if (arg == "--machine") {
            LUISA_ASSERT(i + 1 < argc, "--machine needs a value.");
            opt.machine = argv[++i];
        } else if (arg == "--driver") {
            LUISA_ASSERT(i + 1 < argc, "--driver needs a value.");
            opt.driver = argv[++i];
        } else if (arg == "--filesystem") {
            LUISA_ASSERT(i + 1 < argc, "--filesystem needs a value.");
            opt.filesystem = argv[++i];
        } else if (arg == "--route-label") {
            LUISA_ASSERT(i + 1 < argc, "--route-label needs a value.");
            opt.route_label = argv[++i];
        } else {
            LUISA_ERROR_WITH_LOCATION("Unknown or incomplete option \"{}\".", argv[i]);
            return 1;
        }
    }
    // The four environment labels end up in a single CSV cell, so a comma would
    // silently split the row: replace it instead of producing a broken recording.
    auto sanitize_label = [](std::string &label) noexcept {
        for (auto &c : label) {
            if (c == ',' || c == '\n' || c == '\r') { c = ';'; }
        }
    };
    sanitize_label(opt.machine);
    sanitize_label(opt.driver);
    sanitize_label(opt.filesystem);
    sanitize_label(opt.route_label);
    auto const want_upload = opt.direction == Direction::Upload || opt.direction == Direction::Both;
    auto const want_download = opt.direction == Direction::Download || opt.direction == Direction::Both;
    // The extended CSV metadata is written whenever the run is no longer the
    // historical upload-only, legacy-route measurement, so a default recording
    // stays diffable against the archived pre-06 baselines.  An explicitly labelled
    // run is extended too: the machine/driver/filesystem/route labels are exactly
    // the evidence a recording is archived with, so they must never be dropped just
    // because the direction and the route happen to be the defaults.
    auto const extended_csv =
        want_download || opt.upload_mode != UploadMode::Legacy ||
        !opt.machine.empty() || !opt.driver.empty() ||
        !opt.filesystem.empty() || !opt.route_label.empty();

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
            "the cuda, dx or vk backend.",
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

    // ---- route selection (no fatal guard is entered on a bad request) ------
    auto const capabilities = ext->query_capabilities();
    if (want_download && !capabilities.supports_download) {
        LUISA_WARNING("Backend \"{}\" reports DStorageCapabilities::supports_download = "
                      "false, so it has no download engine; run the upload direction "
                      "only (--direction upload).",
                      backend);
        return 1;
    }
    // The upload route is only prechecked when the run really creates an upload
    // stream: `--direction download --upload-mode host-staged` never touches it, so
    // it must not fail on a capability that this run would not use.
    if (want_upload && opt.upload_mode == UploadMode::HostStaged &&
        !capabilities.supports_upload_host_staged_io) {
        LUISA_WARNING("--upload-mode host-staged needs "
                      "DStorageCapabilities::supports_upload_host_staged_io, which "
                      "backend \"{}\" reports as false; the upload route cannot be "
                      "A/B'd here.",
                      backend);
        return 1;
    }
    auto const upload_file_io_mode =
        opt.upload_mode == UploadMode::HostStaged
            ? DStorageUploadFileIOMode::HostStaged
            : DStorageUploadFileIOMode::Legacy;
    auto const download_file_io_mode =
        opt.download_file_io == DownloadFileIOModeSelect::HostStaged
            ? DStorageFileIOMode::HostStaged
            : DStorageFileIOMode::Auto;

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
    LUISA_INFO("  {:<18}{}", "direction",
               opt.direction == Direction::Upload ? "upload"
               : opt.direction == Direction::Download ? "download"
                                                      : "both");
    LUISA_INFO("  {:<18}{}", "upload file route (requested)",
               dstorage_upload_file_io_mode_name(upload_file_io_mode));
    LUISA_INFO("  {:<18}{}", "download file route (requested)",
               dstorage_file_io_mode_name(download_file_io_mode));
    LUISA_INFO("  {:<18}{}", "supports_gdeflate", supports_gdeflate ? "yes" : "no");
    LUISA_INFO("  {:<18}{}", "supports_download", capabilities.supports_download ? "yes" : "no");
    LUISA_INFO("  {:<18}{}", "download hw-direct", capabilities.download_hardware_direct_io ? "yes" : "no");
    LUISA_INFO("  {:<18}{}", "native file download", capabilities.supports_native_file_download ? "yes" : "no");
    LUISA_INFO("  {:<18}{}", "upload host-staged", capabilities.supports_upload_host_staged_io ? "yes" : "no");
    LUISA_INFO("  {:<18}{}", "temp dir", opt.dir.string());
    LUISA_INFO("  {:<18}{}", "verification", opt.verify ? "on" : "off");
    LUISA_INFO("  {:<18}{}", "csv metadata", extended_csv ? "extended" : "legacy (15 columns)");
    LUISA_INFO("===========================================================================================");

    luisa::vector<CaseResult> results;
    results.reserve(20u);
    auto any_failed = false;

    // All device-side resources (files, pinned ranges, streams, buffers) live in
    // this scope so that they are destroyed before the temporary directory is
    // removed: Windows refuses to delete files that are still open.
    //
    // The upload block below is the unchanged phase-01..05 benchmark: it only runs
    // when the selected direction includes upload, so `--direction download`
    // neither prepares the upload fixtures nor touches their 20 cases.
    if (want_upload) {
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
        // The *file* stream is the one that carries the requested upload route:
        // `--upload-mode host-staged` has to reach the backend through
        // `DStorageStreamOption::upload_file_io_mode` (a stream option), not only
        // through the printed banner.  The memory stream has no file side at all, so
        // it keeps the `Legacy` default and is never forced.
        auto file_stream_option =
            DStorageStreamOption{DStorageStreamSource::FileSource, staging_bytes};
        file_stream_option.upload_file_io_mode = upload_file_io_mode;
        Stream file_stream = ext->create_stream(file_stream_option);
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
            // Final backlog of the case's own stream, sampled once the last timed
            // round retired.  A value, never a duration.
            auto const final_status = ext->query_queue_status(stream_of(c));
            Clock verify_clock;
            verify_clock.tic();
            auto verified = opt.verify ? verify_case(c) : true;
            auto verify_ms = verify_clock.toc();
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

            result.verify_ms = verify_ms;
            if (extended_csv) {
                // The upload rows carry the same column set as the download rows, but
                // the two route columns are *not* the same thing:
                //  * `requested_*` is the mode this run asked the stream for;
                //  * `selected_*` is the per-file report of `query_file_info()` for
                //    the case's own source handle.
                // Only a disk source has a file handle to report.  A pinned host
                // source is *not* a file, so `query_file_info()` is never called on
                // it and the row says so explicitly.
                result.direction = "upload";
                result.destination = "device-buffer";
                result.file_mode = "read";
                result.host_mode = c.source == CaseSource::Disk ? "none" : "pinned";
                result.requested_upload_mode =
                    luisa::string{dstorage_upload_file_io_mode_name(upload_file_io_mode)};
                result.requested_download_mode =
                    luisa::string{dstorage_file_io_mode_name(download_file_io_mode)};
                result.final_pending_requests = final_status.pending_requests;
                result.final_available_slots = final_status.available_slots;
                result.final_pending_bytes = final_status.pending_bytes;
                auto stream_info = ext->query_stream_info(stream_of(c));
                result.stream_type = luisa::string{
                    dstorage_stream_type_name(stream_info.type)};
                result.native_upload_stream = stream_info.native_upload_stream_registered;
                result.native_download_stream = stream_info.native_download_stream_registered;
                result.ul_staging_bytes = stream_info.effective_staging_buffer_size;
                result.dl_ring_slots = stream_info.effective_download_ring_slots;
                result.dl_queue_capacity = stream_info.effective_download_queue_capacity;
                result.dl_chunk_bytes = stream_info.effective_download_chunk_size;
                result.dl_staging_bytes = stream_info.effective_download_staging_buffer_size;
                result.io_threads = stream_info.effective_io_threads;
                if (c.source == CaseSource::Disk) {
                    auto file_info = ext->query_file_info(source_of(c, c.ops.front()));
                    result.selected_upload_mode = luisa::string{
                        dstorage_upload_file_io_mode_name(file_info.selected_upload_mode)};
                    result.selected_download_mode = luisa::string{
                        dstorage_file_io_mode_name(file_info.selected_download_mode)};
                    result.hardware_direct_upload = file_info.hardware_direct_upload;
                    result.hardware_direct_download = file_info.hardware_direct_download;
                    result.committed_bytes = file_info.committed_logical_size;
                    result.reserved_bytes = file_info.reserved_size;
                    result.growth_failed = file_info.growth_failed;
                    result.route_limited = file_info.route_limited_by_mapping_coherence;
                    result.upload_offset_alignment = file_info.upload_file_offset_alignment;
                    result.download_offset_alignment = file_info.download_file_offset_alignment;
                    result.download_size_alignment = file_info.download_file_size_alignment;
                } else {
                    // A pinned host range is a `MemorySource`, not a file: it has no
                    // file route, and `query_file_info()` is a *file* query.  The
                    // columns keep the `n/a` defaults and the note says why.
                    result.selected_upload_mode = "n/a";
                    result.selected_download_mode = "n/a";
                    result.note = "pinned host source: no file route to report";
                }
            }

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

    // ---- download workloads (device -> host), opt-in ----------------------
    // Everything below is the phase-06 direction: one device buffer filled with the
    // very same deterministic pattern the upload cases read, one Download stream and
    // one destination per workload.  Verification compares the published bytes *and*
    // every byte the workload must not touch (the fixed-file prefix/suffix guard, the
    // zero-filled reservation gap, the untouched host tail).
    if (want_download) {
        std::error_code dl_ec;
        std::filesystem::create_directories(opt.dir, dl_ec);
        if (dl_ec) {
            LUISA_ERROR_WITH_LOCATION("Cannot create the temporary directory \"{}\": {}",
                                      opt.dir.string(), dl_ec.message());
            return 1;
        }
        luisa::vector<uint8_t> dl_pattern(large_bytes);
        fill_pattern(dl_pattern.data(), dl_pattern.size(), 0u);
        // Prefix of the positioned-grow workload: a *different* deterministic
        // pattern, so a lost prefix cannot masquerade as a correct one.
        luisa::vector<uint8_t> dl_prefix(kGapPrefixBytes);
        fill_pattern(dl_prefix.data(), dl_prefix.size(), 0x5150u);
        auto const dl_guard_bytes = opt.download_guard_mb * kMiB;

        auto dl_compute_stream = device.create_stream(StreamTag::COPY);
        auto dl_src_buf = device.create_buffer<uint8_t>(large_bytes);
        dl_compute_stream << dl_src_buf.copy_from(
                                 luisa::span<const uint8_t>{dl_pattern.data(),
                                                            dl_pattern.size()})
                          << synchronize();
        Stream dl_stream = ext->create_stream(DStorageStreamOption{
            .source = DStorageStreamSource::FileSource,
            .staging_buffer_size = staging_bytes,
            .type = DStorageStreamType::Download,
            .download_file_io_mode = download_file_io_mode});
        if (!dl_stream) {
            LUISA_ERROR_WITH_LOCATION("Failed to create the DirectStorage download stream.");
            return 1;
        }
        auto const dl_stream_info = ext->query_stream_info(dl_stream);
        LUISA_INFO("Download stream route: type = {}, ring = {} slot(s), chunk = {} byte(s), "
                   "budget = {} byte(s), queue capacity = {}, io threads = {}{}.",
                   dstorage_stream_type_name(dl_stream_info.type),
                   dl_stream_info.effective_download_ring_slots,
                   dl_stream_info.effective_download_chunk_size,
                   dl_stream_info.effective_download_staging_buffer_size,
                   dl_stream_info.effective_download_queue_capacity,
                   dl_stream_info.effective_io_threads,
                   dl_stream_info.effective_download_ring_slots == 0u
                       ? " (all zero = the backend does not report its geometry)"
                       : "");

        enum class DlKind : uint8_t {
            FixedFile,
            ChunkedFile,
            StrictFile,
            GrowFile,
            GapFile,
            AppendFile,
            OwnedHost,
            RawHost
        };
        struct DlWorkload {
            const char *name{""};
            const char *label{""};
            const char *destination{"file-fixed"};
            const char *file_mode{"fixed"};
            const char *host_mode{"none"};
            DlKind kind{DlKind::FixedFile};
            luisa::vector<ReadOp> ops;
            size_t total_bytes{0u};
            size_t request_bytes{0u};
            bool strict{false};
            bool supported{true};
            luisa::string skip_reason;
        };
        // Destination state of one workload.  A growing/append destination is
        // re-created for every round (the shared frontier moves), a fixed one is
        // re-written in place.
        struct DlState {
            std::filesystem::path path;
            luisa::unique_ptr<DStorageFile> file;
            luisa::unique_ptr<DStorageHostMemory> owned;
            luisa::vector<uint8_t> raw;
            luisa::vector<luisa::shared_ptr<DStorageAppendReceipt>> receipts;
        };

        auto const dl_chunk_count = large_bytes / kLargeChunk;
        auto const dl_strict_count = std::min(opt.strict_count, large_bytes / kFragment64K);
        luisa::vector<DlWorkload> dl_workloads;
        auto add_dl = [&dl_workloads](const char *name, const char *label,
                                      const char *destination, const char *file_mode,
                                      const char *host_mode, DlKind kind,
                                      luisa::vector<ReadOp> ops, bool strict) {
            DlWorkload workload;
            workload.name = name;
            workload.label = label;
            workload.destination = destination;
            workload.file_mode = file_mode;
            workload.host_mode = host_mode;
            workload.kind = kind;
            workload.strict = strict;
            workload.request_bytes = 0u;
            workload.total_bytes = 0u;
            for (auto const &op : ops) {
                workload.total_bytes = std::max(workload.total_bytes, op.dst_offset + op.size);
                workload.request_bytes = std::max(workload.request_bytes, op.size);
            }
            workload.ops = std::move(ops);
            dl_workloads.emplace_back(std::move(workload));
        };
        // 1. one whole device range into one fixed file view
        add_dl("dl_file_fixed_whole", "file fixed whole", "file-fixed", "fixed", "none",
               DlKind::FixedFile, luisa::vector<ReadOp>{ReadOp{0u, 0u, 0u, large_bytes}}, false);
        // 2. 16 MiB chunks into fixed file offsets
        {
            luisa::vector<ReadOp> ops;
            ops.reserve(dl_chunk_count);
            for (auto i = size_t{0u}; i < dl_chunk_count; i++) {
                ops.emplace_back(ReadOp{0u, i * kLargeChunk, i * kLargeChunk, kLargeChunk});
            }
            add_dl("dl_file_chunked_ordered", "file chunked ordered", "file-fixed", "fixed",
                   "none", DlKind::ChunkedFile, std::move(ops), false);
        }
        // 3. one 64 KiB request per submission, synchronizing in between
        {
            luisa::vector<ReadOp> ops;
            ops.reserve(dl_strict_count);
            for (auto i = size_t{0u}; i < dl_strict_count; i++) {
                ops.emplace_back(ReadOp{0u, i * kFragment64K, i * kFragment64K, kFragment64K});
            }
            add_dl("dl_file_fixed_strict", "file fixed strict", "file-fixed", "fixed", "none",
                   DlKind::StrictFile, std::move(ops), true);
        }
        // 4. whole range grows a zero-length file
        add_dl("dl_file_grow_whole", "file grow whole", "file-grow", "grow", "none",
               DlKind::GrowFile, luisa::vector<ReadOp>{ReadOp{0u, 0u, 0u, large_bytes}}, false);
        // 5. positioned grow past EOF: the reserved gap has to read as zeros
        add_dl("dl_file_grow_gap", "file grow gap", "file-grow", "grow", "none",
               DlKind::GapFile, luisa::vector<ReadOp>{ReadOp{0u, 0u, 0u, large_bytes}}, false);
        // 6. four append reservations + receipts
        {
            auto append_bytes = large_bytes / 4u;
            luisa::vector<ReadOp> ops;
            ops.reserve(4u);
            for (auto i = size_t{0u}; i < 4u; i++) {
                ops.emplace_back(ReadOp{0u, i * append_bytes, i * append_bytes, append_bytes});
            }
            add_dl("dl_file_append", "file append", "file-append", "append", "none",
                   DlKind::AppendFile, std::move(ops), false);
        }
        // 7. backend-owned Download host memory
        {
            DlWorkload workload;
            workload.name = "dl_host_owned";
            workload.label = "host owned";
            workload.destination = "host-owned";
            workload.file_mode = "host";
            workload.host_mode = "owned";
            workload.kind = DlKind::OwnedHost;
            workload.ops = luisa::vector<ReadOp>{ReadOp{0u, 0u, 0u, large_bytes}};
            workload.total_bytes = large_bytes;
            workload.request_bytes = large_bytes;
            // Only the allocation itself is a precondition here:
            // `supports_zero_copy_host_download` describes the *fast path* of the
            // backend, and a backend without it must still be able to download into
            // its own host memory through its staging ring (that is what the two
            // capabilities distinguish).  Gating the workload on the zero-copy flag
            // would silently skip a destination the public contract supports.
            if (!capabilities.supports_host_allocation) {
                workload.supported = false;
                workload.skip_reason =
                    "DStorageCapabilities::supports_host_allocation is false";
            }
            dl_workloads.emplace_back(std::move(workload));
        }
        // 8. caller-owned raw host bytes
        {
            DlWorkload workload;
            workload.name = "dl_host_raw";
            workload.label = "host raw";
            workload.destination = "host-raw";
            workload.file_mode = "host";
            workload.host_mode = "raw";
            workload.kind = DlKind::RawHost;
            workload.ops = luisa::vector<ReadOp>{ReadOp{0u, 0u, 0u, large_bytes}};
            workload.total_bytes = large_bytes;
            workload.request_bytes = large_bytes;
            if (!capabilities.supports_external_host_download) {
                workload.supported = false;
                workload.skip_reason =
                    "DStorageCapabilities::supports_external_host_download is false";
            }
            dl_workloads.emplace_back(std::move(workload));
        }

        // One destination file path per workload: a growing destination is
        // truncated before every round, so a run never accumulates temp files.  The
        // workload name already is the file stem (`dl_file_fixed_whole`, ...), so it
        // is used as is - prefixing it again would produce the misleading
        // `dl_dl_*.bin`.
        auto dl_path_of = [&opt](DlWorkload const &workload) {
            return opt.dir / (std::string{workload.name} + ".bin");
        };

        // Builds the destination of the next timed round.  This whole phase
        // (destination creation, sentinel fill, command recording) is excluded from
        // the measured interval and reported as `setup_ms`.
        auto dl_prepare_round = [&](DlWorkload const &workload, DlState &state,
                                    luisa::vector<CommandList> &lists) -> bool {
            state.receipts.clear();
            switch (workload.kind) {
                case DlKind::FixedFile:
                case DlKind::ChunkedFile:
                case DlKind::StrictFile: {
                    if (!state.file) {
                        state.path = dl_path_of(workload);
                        // The fixed write must leave every byte *outside* its view
                        // untouched; only the view's own bytes may change.  The whole
                        // file therefore starts as a sentinel, so a write that
                        // overruns its view, a truncated file or a lost suffix shows
                        // up as modified guard bytes.
                        luisa::vector<uint8_t> baseline(workload.total_bytes + kFileGuard,
                                                        kSentinel);
                        if (!write_binary_file(state.path, baseline.data(), baseline.size())) {
                            LUISA_WARNING("Cannot create the download destination \"{}\".",
                                          state.path.string());
                            return false;
                        }
                        auto file = ext->open_file(
                            state.path.string(),
                            DStorageFileOpenOption{.access = DStorageFileAccess::ReadWrite});
                        if (!file) {
                            LUISA_WARNING("Cannot open \"{}\" as a ReadWrite DStorage file.",
                                          state.path.string());
                            return false;
                        }
                        state.file = luisa::make_unique<DStorageFile>(std::move(file));
                    }
                    break;
                }
                case DlKind::GrowFile:
                case DlKind::AppendFile: {
                    // A growing destination has to start from an empty file.  The
                    // previous round's handle is released first: on Windows a path
                    // cannot be re-created while a writable handle to it is alive.
                    state.file.reset();
                    state.path = dl_path_of(workload);
                    auto file = ext->create_file(state.path.string(), 0u);
                    if (!file) {
                        LUISA_WARNING("Cannot create the download destination \"{}\".",
                                      state.path.string());
                        return false;
                    }
                    state.file = luisa::make_unique<DStorageFile>(std::move(file));
                    break;
                }
                case DlKind::GapFile: {
                    // An existing 64 KiB prefix, then a positioned grow past EOF with
                    // a 64 KiB hole: the prefix has to survive, the hole has to read
                    // as zeros and the payload has to land exactly.
                    state.file.reset();
                    state.path = dl_path_of(workload);
                    if (!write_binary_file(state.path, dl_prefix.data(), dl_prefix.size())) {
                        LUISA_WARNING("Cannot create the download destination \"{}\".",
                                      state.path.string());
                        return false;
                    }
                    auto file = ext->open_file(
                        state.path.string(),
                        DStorageFileOpenOption{.access = DStorageFileAccess::ReadWrite});
                    if (!file) {
                        LUISA_WARNING("Cannot open \"{}\" as a ReadWrite DStorage file.",
                                      state.path.string());
                        return false;
                    }
                    if (file.size_bytes() != kGapPrefixBytes) {
                        LUISA_WARNING("The positioned-grow prefix of \"{}\" is {} byte(s), "
                                      "expected {}.",
                                      state.path.string(), file.size_bytes(), kGapPrefixBytes);
                        return false;
                    }
                    state.file = luisa::make_unique<DStorageFile>(std::move(file));
                    break;
                }
                case DlKind::OwnedHost: {
                    if (!state.owned) {
                        auto owned = ext->allocate_host_memory(
                            workload.total_bytes + dl_guard_bytes,
                            DStorageHostMemoryOption{.usage = DStorageHostMemoryUsage::Download});
                        if (!owned) {
                            LUISA_WARNING("Cannot allocate {} byte(s) of Download host memory.",
                                          workload.total_bytes + dl_guard_bytes);
                            return false;
                        }
                        // Sentinel the whole range so the untouched tail is checked.
                        std::memset(owned.data(), kSentinel, owned.size_bytes());
                        state.owned = luisa::make_unique<DStorageHostMemory>(std::move(owned));
                    }
                    break;
                }
                case DlKind::RawHost: {
                    if (state.raw.empty()) {
                        state.raw.assign(workload.total_bytes + dl_guard_bytes, kSentinel);
                    }
                    break;
                }
            }

            // ---- command recording (untimed) ------------------------------
            auto make_command = [&](ReadOp const &op) -> luisa::unique_ptr<DStorageWriteCommand> {
                switch (workload.kind) {
                    case DlKind::GrowFile:
                        return state.file->copy_from(
                            0u, DStorageDeviceView{dl_src_buf.view(op.src_offset, op.size)});
                    case DlKind::GapFile:
                        return state.file->copy_from(
                            kGapPrefixBytes + kGapBytes,
                            DStorageDeviceView{dl_src_buf.view(op.src_offset, op.size)});
                    case DlKind::AppendFile: {
                        auto request = state.file->append_from(
                            DStorageDeviceView{dl_src_buf.view(op.src_offset, op.size)});
                        state.receipts.emplace_back(request.receipt);
                        return std::move(request.command);
                    }
                    case DlKind::OwnedHost:
                        return DStorageDeviceView{dl_src_buf.view(op.src_offset, op.size)}
                            .copy_to(*state.owned);
                    case DlKind::RawHost:
                        return DStorageDeviceView{dl_src_buf.view(op.src_offset, op.size)}
                            .copy_to(state.raw.data(), state.raw.size());
                    case DlKind::FixedFile:
                    case DlKind::ChunkedFile:
                    case DlKind::StrictFile:
                    default:
                        return DStorageDeviceView{dl_src_buf.view(op.src_offset, op.size)}
                            .copy_to(state.file->view(op.dst_offset, op.size));
                }
            };
            lists.clear();
            if (workload.strict) {
                lists.reserve(workload.ops.size());
                for (auto const &op : workload.ops) {
                    CommandList list;
                    list.reserve(1u, 0u);
                    list << make_command(op);
                    lists.emplace_back(std::move(list));
                }
            } else {
                CommandList list;
                list.reserve(workload.ops.size(), 0u);
                for (auto const &op : workload.ops) { list << make_command(op); }
                lists.emplace_back(std::move(list));
            }
            return true;
        };

        // Byte-exact verification of the current destination state, including every
        // byte the workload must not touch.
        auto dl_verify = [&](DlWorkload const &workload, DlState &state) -> bool {
            auto const case_name = luisa::string_view{workload.name};
            switch (workload.kind) {
                case DlKind::FixedFile:
                case DlKind::ChunkedFile:
                case DlKind::StrictFile: {
                    auto size = file_size_or_max(state.path);
                    if (size != workload.total_bytes + kFileGuard) {
                        LUISA_WARNING("verification FAILED for \"{}\": the file is {} byte(s), "
                                      "expected {} (payload {} + guard {}).",
                                      case_name, size, workload.total_bytes + kFileGuard,
                                      workload.total_bytes, kFileGuard);
                        return false;
                    }
                    luisa::vector<uint8_t> bytes;
                    if (!read_binary_file(state.path, bytes)) {
                        LUISA_WARNING("verification FAILED for \"{}\": cannot read back \"{}\".",
                                      case_name, state.path.string());
                        return false;
                    }
                    if (!report_mismatch("payload", case_name,
                                         luisa::span<const uint8_t>{bytes.data(),
                                                                    workload.total_bytes},
                                         luisa::span<const uint8_t>{dl_pattern.data(),
                                                                    workload.total_bytes})) {
                        return false;
                    }
                    auto guard = luisa::span<const uint8_t>{
                        bytes.data() + workload.total_bytes, kFileGuard};
                    if (!all_bytes_are(guard, kSentinel)) {
                        LUISA_WARNING("verification FAILED for \"{}\": the {} byte(s) of guard "
                                      "after the fixed write were modified.",
                                      case_name, kFileGuard);
                        return false;
                    }
                    return true;
                }
                case DlKind::GrowFile: {
                    auto size = file_size_or_max(state.path);
                    if (size != workload.total_bytes) {
                        LUISA_WARNING("verification FAILED for \"{}\": the grown file is {} "
                                      "byte(s), expected {}.",
                                      case_name, size, workload.total_bytes);
                        return false;
                    }
                    luisa::vector<uint8_t> bytes;
                    if (!read_binary_file(state.path, bytes)) { return false; }
                    return report_mismatch("grown bytes", case_name,
                                           luisa::span<const uint8_t>{bytes.data(), bytes.size()},
                                           luisa::span<const uint8_t>{dl_pattern.data(),
                                                                      workload.total_bytes});
                }
                case DlKind::GapFile: {
                    auto expected_size = kGapPrefixBytes + kGapBytes + workload.total_bytes;
                    auto size = file_size_or_max(state.path);
                    if (size != expected_size) {
                        LUISA_WARNING("verification FAILED for \"{}\": the file is {} byte(s), "
                                      "expected {} (prefix {} + gap {} + payload {}).",
                                      case_name, size, expected_size, kGapPrefixBytes,
                                      kGapBytes, workload.total_bytes);
                        return false;
                    }
                    luisa::vector<uint8_t> bytes;
                    if (!read_binary_file(state.path, bytes)) { return false; }
                    if (!report_mismatch("prefix", case_name,
                                         luisa::span<const uint8_t>{bytes.data(),
                                                                    kGapPrefixBytes},
                                         luisa::span<const uint8_t>{dl_prefix.data(),
                                                                    kGapPrefixBytes})) {
                        return false;
                    }
                    auto gap = luisa::span<const uint8_t>{bytes.data() + kGapPrefixBytes,
                                                          kGapBytes};
                    if (!all_bytes_are(gap, 0u)) {
                        LUISA_WARNING("verification FAILED for \"{}\": the {} byte(s) reservation "
                                      "gap of the positioned grow is not zero.",
                                      case_name, kGapBytes);
                        return false;
                    }
                    return report_mismatch(
                        "positioned payload", case_name,
                        luisa::span<const uint8_t>{bytes.data() + kGapPrefixBytes + kGapBytes,
                                                   workload.total_bytes},
                        luisa::span<const uint8_t>{dl_pattern.data(), workload.total_bytes});
                }
                case DlKind::AppendFile: {
                    auto size = file_size_or_max(state.path);
                    auto const append_bytes = workload.total_bytes / 4u;
                    if (size != workload.total_bytes) {
                        LUISA_WARNING("verification FAILED for \"{}\": the appended file is {} "
                                      "byte(s), expected {}.",
                                      case_name, size, workload.total_bytes);
                        return false;
                    }
                    if (state.receipts.size() != 4u) {
                        LUISA_WARNING("verification FAILED for \"{}\": {} append receipt(s), "
                                      "expected 4.",
                                      case_name, state.receipts.size());
                        return false;
                    }
                    for (auto i = size_t{0u}; i < state.receipts.size(); i++) {
                        auto const &receipt = state.receipts[i];
                        if (receipt == nullptr || !receipt->complete()) {
                            LUISA_WARNING("verification FAILED for \"{}\": append {} did not "
                                          "complete.",
                                          case_name, i);
                            return false;
                        }
                        auto want_offset = i * append_bytes;
                        auto want_committed = (i + 1u) * append_bytes;
                        if (receipt->offset_bytes() != want_offset ||
                            receipt->committed_size() != want_committed) {
                            LUISA_WARNING("verification FAILED for \"{}\": append {} reserved "
                                          "offset {} / committed {}, expected {} / {}.",
                                          case_name, i, receipt->offset_bytes(),
                                          receipt->committed_size(), want_offset,
                                          want_committed);
                            return false;
                        }
                    }
                    luisa::vector<uint8_t> bytes;
                    if (!read_binary_file(state.path, bytes)) { return false; }
                    return report_mismatch("appended bytes", case_name,
                                           luisa::span<const uint8_t>{bytes.data(), bytes.size()},
                                           luisa::span<const uint8_t>{dl_pattern.data(),
                                                                      workload.total_bytes});
                }
                case DlKind::OwnedHost: {
                    auto total = workload.total_bytes;
                    if (!state.owned || state.owned->size_bytes() < total) {
                        LUISA_WARNING("verification FAILED for \"{}\": the owned host "
                                      "allocation is smaller than the payload.",
                                      case_name);
                        return false;
                    }
                    auto *data = static_cast<const uint8_t *>(state.owned->data());
                    if (data == nullptr) { return false; }
                    if (!report_mismatch("owned host bytes", case_name,
                                         luisa::span<const uint8_t>{data, total},
                                         luisa::span<const uint8_t>{dl_pattern.data(), total})) {
                        return false;
                    }
                    if (!all_bytes_are(luisa::span<const uint8_t>{
                                           data + total, state.owned->size_bytes() - total},
                                       kSentinel)) {
                        LUISA_WARNING("verification FAILED for \"{}\": the host tail after the "
                                      "download was modified.",
                                      case_name);
                        return false;
                    }
                    return true;
                }
                case DlKind::RawHost: {
                    auto total = workload.total_bytes;
                    if (state.raw.size() < total) {
                        LUISA_WARNING("verification FAILED for \"{}\": the raw host "
                                      "range is smaller than the payload.",
                                      case_name);
                        return false;
                    }
                    if (!report_mismatch("raw host bytes", case_name,
                                         luisa::span<const uint8_t>{state.raw.data(), total},
                                         luisa::span<const uint8_t>{dl_pattern.data(), total})) {
                        return false;
                    }
                    if (!all_bytes_are(luisa::span<const uint8_t>{state.raw.data() + total,
                                                                  state.raw.size() - total},
                                       kSentinel)) {
                        LUISA_WARNING("verification FAILED for \"{}\": the raw host tail after "
                                      "the download was modified.",
                                      case_name);
                        return false;
                    }
                    return true;
                }
            }
            return false;
        };

        LUISA_INFO("Download workloads: {} MiB payload each, {} guard byte(s), {} round(s) "
                   "+ {} warmup.",
                   opt.large_mb, dl_guard_bytes, opt.rounds, opt.warmup);
        luisa::string dl_rule;
        dl_rule.reserve(155u);
        for (auto i = 0u; i < 155u; i++) { dl_rule.push_back('-'); }
        LUISA_INFO("{:<30}|{:<6}|{:<26}|{:>6}|{:>10}|{:>9}|{:>10}|{:>10}|{:>10}|{:>10}|{:>10}|{:>10}|{:>12}|{:>7}",
                   "Case", "Source", "Pattern", "Reqs", "ReqSize", "TotalMiB",
                   "First(ms)", "Min(ms)", "Med(ms)", "Mean(ms)", "Max(ms)",
                   "Med(GB/s)", "Req/s", "Verify");
        LUISA_INFO("{}", dl_rule.c_str());

        for (auto const &workload : dl_workloads) {
            if (!workload.supported) {
                LUISA_INFO("Skipping download workload \"{}\": {}.", workload.name,
                           workload.skip_reason);
                continue;
            }
            DlState state;
            luisa::vector<CommandList> lists;
            luisa::vector<double> samples;
            samples.reserve(opt.rounds);
            auto first_ms = 0.0;
            auto first_recorded = false;
            auto setup_ms = 0.0;
            auto prepared = true;
            auto const total_rounds = opt.warmup + opt.rounds;
            for (auto round = size_t{0u}; round < total_rounds && prepared; round++) {
                Clock setup_clock;
                setup_clock.tic();
                prepared = dl_prepare_round(workload, state, lists);
                setup_ms += setup_clock.toc();
                if (!prepared) { break; }
                Clock clock;
                clock.tic();
                for (auto &list : lists) { dl_stream << list.commit() << synchronize(); }
                auto ms = clock.toc();
                if (!first_recorded) {
                    first_ms = ms;
                    first_recorded = true;
                }
                if (round >= opt.warmup) { samples.push_back(ms); }
            }
            if (!prepared || samples.empty()) {
                LUISA_WARNING("Download workload \"{}\" could not be prepared; skipping it.",
                              workload.name);
                any_failed = true;
                continue;
            }
            auto stats = summarize(std::move(samples));
            // Final backlog of the download stream, sampled once the last timed round
            // retired.  A value, never a duration.
            auto const final_status = ext->query_queue_status(dl_stream);
            // The route report has to be read while the handle is still open, and the
            // handle is then released *before* the verification reads the file from
            // the OS: a backend may open a writable file without sharing (Windows
            // refuses a second open of such a file), and every `DStorageFile` is safe
            // to destroy once the stream synchronized.
            auto has_file_info = state.file != nullptr;
            auto file_info = has_file_info ? ext->query_file_info(*state.file)
                                           : DStorageFileInfo{};
            state.file.reset();
            Clock verify_clock;
            verify_clock.tic();
            auto verified = opt.verify ? dl_verify(workload, state) : true;
            auto verify_ms = verify_clock.toc();
            any_failed = any_failed || !verified;

            CaseResult result;
            result.name = luisa::string{workload.name};
            result.source = "device";
            result.pattern = luisa::string{workload.label};
            result.requests = workload.ops.size();
            result.request_bytes = workload.request_bytes;
            result.total_bytes = workload.total_bytes;
            result.first_ms = first_ms;
            result.min_ms = stats.min;
            result.median_ms = stats.median;
            result.mean_ms = stats.mean;
            result.max_ms = stats.max;
            result.gbps = stats.median > 0.0
                              ? static_cast<double>(workload.total_bytes) / (stats.median * 1e6)
                              : 0.0;
            result.requests_per_s = stats.median > 0.0
                                        ? static_cast<double>(workload.ops.size()) /
                                              (stats.median * 1e-3)
                                        : 0.0;
            result.verified = verified;
            result.direction = "download";
            result.destination = luisa::string{workload.destination};
            result.file_mode = luisa::string{workload.file_mode};
            result.host_mode = luisa::string{workload.host_mode};
            result.stream_type = luisa::string{
                dstorage_stream_type_name(dl_stream_info.type)};
            result.native_download_stream = dl_stream_info.native_download_stream_registered;
            result.native_upload_stream = dl_stream_info.native_upload_stream_registered;
            result.dl_ring_slots = dl_stream_info.effective_download_ring_slots;
            result.dl_queue_capacity = dl_stream_info.effective_download_queue_capacity;
            result.dl_chunk_bytes = dl_stream_info.effective_download_chunk_size;
            result.dl_staging_bytes = dl_stream_info.effective_download_staging_buffer_size;
            result.io_threads = dl_stream_info.effective_io_threads;
            result.setup_ms = setup_ms / static_cast<double>(total_rounds);
            result.verify_ms = verify_ms;
            result.requested_upload_mode =
                luisa::string{dstorage_upload_file_io_mode_name(upload_file_io_mode)};
            result.requested_download_mode =
                luisa::string{dstorage_file_io_mode_name(download_file_io_mode)};
            result.final_pending_requests = final_status.pending_requests;
            result.final_available_slots = final_status.available_slots;
            result.final_pending_bytes = final_status.pending_bytes;
            if (has_file_info) {
                result.selected_upload_mode =
                    luisa::string{dstorage_upload_file_io_mode_name(
                        file_info.selected_upload_mode)};
                result.selected_download_mode =
                    luisa::string{dstorage_file_io_mode_name(
                        file_info.selected_download_mode)};
                result.hardware_direct_upload = file_info.hardware_direct_upload;
                result.hardware_direct_download = file_info.hardware_direct_download;
                result.committed_bytes = file_info.committed_logical_size;
                result.reserved_bytes = file_info.reserved_size;
                result.growth_failed = file_info.growth_failed;
                result.route_limited = file_info.route_limited_by_mapping_coherence;
                result.upload_offset_alignment = file_info.upload_file_offset_alignment;
                result.download_offset_alignment = file_info.download_file_offset_alignment;
                result.download_size_alignment = file_info.download_file_size_alignment;
                result.note = luisa::format(
                    "file route: per-file backend report; stream requested {}",
                    dstorage_file_io_mode_name(download_file_io_mode));
            } else {
                // A host destination is not a file: the per-file report is `n/a` and
                // the note names the requested stream mode instead of pretending the
                // host row carries a file route.
                result.selected_upload_mode = "n/a";
                result.selected_download_mode = "n/a";
                result.note = luisa::format(
                    "host destination: no file route; stream requested {}",
                    dstorage_file_io_mode_name(download_file_io_mode));
            }
            LUISA_INFO("{:<30}|{:<6}|{:<26}|{:>6}|{:>10}|{:>9.3f}|{:>10.3f}|{:>10.3f}|{:>10.3f}|{:>10.3f}|{:>10.3f}|{:>10.2f}|{:>12.1f}|{:>7}",
                       result.name.c_str(), result.source.c_str(), result.pattern.c_str(),
                       result.requests, result.request_bytes,
                       static_cast<double>(result.total_bytes) / static_cast<double>(kMiB),
                       result.first_ms, result.min_ms, result.median_ms,
                       result.mean_ms, result.max_ms, result.gbps, result.requests_per_s,
                       verify_text(opt.verify, result.verified));
            results.emplace_back(std::move(result));
        }
        LUISA_INFO("{}", dl_rule.c_str());
    }// <- download files/streams die here, before the directory is removed

    // ---- CSV ----------------------------------------------------------
    // A default run keeps the historical 15-column layout so a new recording can be
    // diffed against the archived pre-06 baselines.  A run that includes download
    // workloads, a non-legacy upload route or an explicit metadata label appends the
    // metadata columns:
    //  * `requested_*` = the mode this run asked the stream for;
    //  * `file_report_selected_*` = the *per-file backend report* of
    //    `query_file_info()` (`n/a` for a pinned/owned host row, which has no file
    //    route at all);
    //  * geometry/route flags from `query_stream_info()` / `query_file_info()`;
    //  * `final_*` = `query_queue_status()` sampled after the last timed round;
    //  * the free-form `--machine/--driver/--filesystem/--route-label` labels.
    // `verified` reads `skip` in an extended run when `--no-verify` was given; the
    // legacy 15-column layout keeps its historical `true` so an old recording still
    // diffs cleanly.
    if (!opt.csv_path.empty()) {
        std::ofstream csv{opt.csv_path, std::ios::out | std::ios::trunc};
        if (!csv) {
            LUISA_WARNING("Cannot open the CSV file \"{}\" for writing; skipping CSV output.",
                          opt.csv_path);
        } else {
            csv << "backend,case,source,pattern,requests,req_bytes,total_bytes,"
                   "first_ms,min_ms,median_ms,mean_ms,max_ms,median_gbps,req_per_s,verified";
            if (extended_csv) {
                csv << ",direction,destination,file_mode,host_mode,stream_type,"
                       "requested_upload_file_io_mode,requested_download_file_io_mode,"
                       "file_report_selected_upload_mode,file_report_selected_download_mode,"
                       "hardware_direct_upload,hardware_direct_download,"
                       "native_upload_stream_registered,native_download_stream_registered,"
                       "ul_staging_bytes,dl_ring_slots,dl_chunk_bytes,dl_staging_bytes,dl_queue_capacity,"
                       "io_threads,committed_bytes,reserved_bytes,growth_failed,"
                       "route_limited_by_mapping_coherence,upload_file_offset_alignment,"
                       "download_file_offset_alignment,download_file_size_alignment,"
                       "final_pending_requests,final_available_slots,final_pending_bytes,"
                       "machine,driver,filesystem,route_label,"
                       "setup_ms,verify_ms,notes";
            }
            csv << '\n';
            for (auto const &r : results) {
                csv << backend << ',' << r.name << ',' << r.source << ',' << r.pattern << ','
                    << r.requests << ',' << r.request_bytes << ',' << r.total_bytes << ','
                    << std::fixed << std::setprecision(6)
                    << r.first_ms << ',' << r.min_ms << ',' << r.median_ms << ','
                    << r.mean_ms << ',' << r.max_ms << ','
                    << std::setprecision(3) << r.gbps << ','
                    << std::setprecision(1) << r.requests_per_s << ','
                    // An extended recording says `skip` when verification did not
                    // run: `true` would claim a check that never happened.  The
                    // legacy 15-column layout keeps its historical value so an old
                    // recording stays diffable.
                    << (extended_csv ? (opt.verify ? (r.verified ? "true" : "false")
                                                   : "skip")
                                     : (r.verified ? "true" : "false"));
                if (extended_csv) {
                    // Timings: `*_ms` above are end-to-end (submit + execute + wait).
                    // `setup_ms` (destination creation + recording) and `verify_ms` (the
                    // byte-exact verification) are excluded from them and reported here;
                    // the public contract exposes no per-stage GPU/IO timing, so none is
                    // reported.
                    csv << ',' << r.direction << ',' << r.destination << ',' << r.file_mode
                        << ',' << r.host_mode << ',' << r.stream_type
                        << ',' << r.requested_upload_mode
                        << ',' << r.requested_download_mode
                        << ',' << r.selected_upload_mode << ',' << r.selected_download_mode
                        << ',' << (r.hardware_direct_upload ? "true" : "false")
                        << ',' << (r.hardware_direct_download ? "true" : "false")
                        << ',' << (r.native_upload_stream ? "true" : "false")
                        << ',' << (r.native_download_stream ? "true" : "false")
                        << ',' << r.ul_staging_bytes
                        << ',' << r.dl_ring_slots << ',' << r.dl_chunk_bytes
                        << ',' << r.dl_staging_bytes << ',' << r.dl_queue_capacity
                        << ',' << r.io_threads << ',' << r.committed_bytes
                        << ',' << r.reserved_bytes
                        << ',' << (r.growth_failed ? "true" : "false")
                        << ',' << (r.route_limited ? "true" : "false")
                        << ',' << r.upload_offset_alignment
                        << ',' << r.download_offset_alignment
                        << ',' << r.download_size_alignment
                        << ',' << r.final_pending_requests
                        << ',' << r.final_available_slots
                        << ',' << r.final_pending_bytes
                        << ',' << opt.machine << ',' << opt.driver << ',' << opt.filesystem
                        << ',' << opt.route_label
                        << ',' << std::setprecision(6) << r.setup_ms
                        << ',' << std::setprecision(6) << r.verify_ms
                        << ',' << r.note;
                }
                csv << '\n';
            }
            csv.flush();
            LUISA_INFO("Wrote {} row(s) to the CSV file \"{}\" ({} metadata).", results.size(),
                       opt.csv_path, extended_csv ? "extended" : "legacy");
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
