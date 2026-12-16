// Host-only tests for the unique CUDA compute-kernel entry naming helper
// (src/backends/cuda/cuda_kernel_entry.h, profiling plan A1).
// This test covers:
// - deterministic hash-suffixed names for kernels with and without an option name
// - sanitization of arbitrary ShaderOption::name characters
// - distinct kernels/hashes produce distinct `luisa_kernel_...` symbols
// - compute entries never collide with the legacy `kernel_main` symbol

#include "ut/ut.hpp"
#include "cuda_kernel_entry.h"

using namespace luisa;
using namespace luisa::compute::cuda;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

void test_default_name_uses_hash() {
    auto a = make_cuda_kernel_entry_name(0x0123456789abcdefull);
    auto b = make_cuda_kernel_entry_name(0x0123456789abcde0ull);
    expect(a == "luisa_kernel_0123456789abcdef") << a;
    expect(b == "luisa_kernel_0123456789abcde0") << b;
    expect(a != b) << "distinct kernel hashes must produce distinct entry symbols";
    expect(a != "kernel_main" && b != "kernel_main")
        << "compute kernels must no longer be named kernel_main";
}

void test_sanitized_option_name() {
    expect(make_cuda_kernel_entry_name(0x1234u, "elementwise_256") ==
           "luisa_kernel_elementwise_256_0000000000001234");
    expect(make_cuda_kernel_entry_name(0x1234u, "foo bar/baz::qux") ==
           "luisa_kernel_foo_bar_baz_qux_0000000000001234")
        << "non [A-Za-z0-9_] characters must collapse to underscores";
    expect(make_cuda_kernel_entry_name(0x1234u, "__leading___underscores__") ==
           "luisa_kernel_leading_underscores_0000000000001234");
    expect(make_cuda_kernel_entry_name(0x1234u, "!!!") ==
           "luisa_kernel_0000000000001234")
        << "a name with no identifier characters falls back to the hash-only form";
}

void test_same_name_different_hash_does_not_collide() {
    auto a = make_cuda_kernel_entry_name(0xaaaaull, "shared_name");
    auto b = make_cuda_kernel_entry_name(0xbbbbull, "shared_name");
    expect(a != b) << "hash suffix must disambiguate identical shader names";
    expect(a == "luisa_kernel_shared_name_000000000000aaaa") << a;
    expect(b == "luisa_kernel_shared_name_000000000000bbbb") << b;
}

void test_long_prefix_is_bounded() {
    auto long_name = std::string(200, 'x');
    auto entry = make_cuda_kernel_entry_name(0x42u,
                                              luisa::string_view{long_name.data(), long_name.size()});
    expect(entry.starts_with("luisa_kernel_"));
    expect(entry.ends_with("_0000000000000042"));
    expect(entry.size() <= 14u + 48u + 1u + 16u)
        << "the readable prefix must stay bounded so PTX symbols remain short";
}

}// namespace

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));
    "cuda_kernel_entry_default_name"_test = test_default_name_uses_hash;
    "cuda_kernel_entry_sanitize_name"_test = test_sanitized_option_name;
    "cuda_kernel_entry_no_collision"_test = test_same_name_different_hash_does_not_collide;
    "cuda_kernel_entry_bounded_prefix"_test = test_long_prefix_is_bounded;
    return 0;
}