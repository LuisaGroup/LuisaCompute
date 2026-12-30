---
name: lc_api
description: Concise LuisaCompute API reference covering DSL (kernels, callables, structs, buffers, atomics, control flow, warp/coop-vector ops, dispatch), AST usage marking and AST-to-XIR lowering, Runtime API (Context, Device, Stream, buffers, images, ray tracing, rasterization, NativeShaderExt, DirectStorage in src/runtime), VSTL containers, and Core library (traits, types, math, logging, no-exception policy, fiber, allocators, STL).
---

# LuisaCompute API Guide

Reference for LuisaCompute DSL, AST/XIR, Runtime API (including `src/runtime` DirectStorage), VSTL, and Core library.

---

## DSL: Kernels, Callables, Structs, Control Flow, Warp & Cooperative Vectors

Refs: `src/tests/unit/dsl/test_{dsl,dsl_sugar,var,callable}.cpp`, `src/tests/unit/runtime/test_{atomic,warp}.cpp`, `src/tests/integration/runtime/test_{rtx,indirect}.cpp`.

### Headers & Core Concepts

```cpp
#include <luisa/dsl/syntax.h> // core DSL (func, buffers, textures, RTX, indirect, ...)
#include <luisa/dsl/sugar.h>  // $ sugar macros
#include <luisa/dsl/struct.h> // LUISA_STRUCT / LUISA_TEMPLATE_STRUCT
using namespace luisa;
using namespace luisa::compute;
```

Concepts: `Kernel1D/2D/3D` (GPU entry), `Callable` (device function), `Var<T>` (DSL variable), `LUISA_STRUCT` (register C++ structs).

### Kernels, Compilation, Dispatch & Block Size

```cpp
Kernel1D k1d = [](BufferVar<float> buf, Var<uint> n) noexcept {
    set_block_size(128u, 1u, 1u); // or set_block_size(make_uint2(16u, 16u))
    set_name("my_kernel");        // or kernel.function()->set_name("...")
    auto i = dispatch_id().x;
    buf.write(i, buf.read(i) + 1.0f);
};
Kernel2D k2d = [](ImageFloat img) noexcept {
    UInt2 p = dispatch_id().xy();
    img.write(p, img.read(p) * 2.0f);
};
Kernel3D k3d = [](VolumeFloat vol) noexcept { UInt3 p = dispatch_id().xyz(); };

auto s1 = device.compile(k1d);
auto s2 = device.compile<2>(raw_2d_lambda); // compile raw lambda directly
stream << s1(buf, n).dispatch(1024u) << s2(img).dispatch(w, h);
```

### Callables

```cpp
Callable add = [](Var<int> a, Var<int> b) noexcept { a.set_name("a"); return a + b; };
// Callables set debug name via add.function_builder()->set_name("...");
Callable<float(float, float)> mul = [](Var<float> a, Var<float> b) noexcept { return a * b; };
Callable<int(int, int)> add_t = []<typename T>(Var<T> a, Var<T> b) noexcept { return cast<int>(a + b); };

// Transitive captures: kernel capturing c2 automatically captures buf + other_buf
Callable c1 = [&buf](UInt i) noexcept { return buf->read(i); };
Callable c2 = [&c1, &other_buf](UInt i) noexcept { return c1(i) + other_buf->read(i); };
Kernel1D k = [&c2] { auto v = c2(dispatch_x()); };

// Multiple return values
Callable add_mul = [](Var<int> a, Var<int> b) noexcept { return compose(a + b, a * b); };
// Var am = add_mul(3, 4); auto sum = am.get<0>(), prod = am.get<1>();
```

### Structs & Variables

```cpp
struct Material { float3 albedo; float roughness; };
LUISA_STRUCT(Material, albedo, roughness) {};

struct Onb { float3 tangent, binormal, normal; };
LUISA_STRUCT(Onb, tangent, binormal, normal) {
    [[nodiscard]] Float3 to_world(Expr<float3> v) const noexcept {
        return v.x * tangent + v.y * binormal + v.z * normal;
    }
}; // Usage: Var<Onb> onb; Float3 w = onb->to_world(v);

// Arrays & templates
struct MDArray { int v[2][3][4]; };
LUISA_STRUCT(MDArray, v) {};
template<typename I, typename V> struct KVPair { I key; V value; };
#define LUISA_KV_T() template<typename I, typename V>
#define LUISA_KV() KVPair<I, V>
LUISA_TEMPLATE_STRUCT(LUISA_KV_T, LUISA_KV, key, value) {};

// Variables, aliases, literals, casts, constants
Var<float> f; Var v = 10; Float x = def(1.0f); Float3 y = def<float3>(1.f, 2.f, 3.f);
// Aliases: Float, Float3, Int, UInt, UInt2, Bool
using namespace dsl_literals;
auto lx = 0._half; auto ly = 0._float; auto lz = 0_ulong2;
Var<float> cf = cast<float>(i); Var<float> cm = i.cast<float>();
UInt bits = as<uint>(f); // bitwise reinterpret (same size)
Constant floats = {1.0f, 2.0f}; // inline or captured outside; floats.read(0) / floats[idx]
```

### Buffers, Atomics & Shared Memory

```cpp
// Buffer & ByteBuffer
buf.read(i); buf.write(i, val);
buf.volatile_read(i); buf.volatile_write(i, val);
bb.volatile_read<float3>(i); bb.volatile_write(i, val);

// Atomics (negative fetch_sub = float add)
buf.atomic(3u).fetch_add(1u);
buf.atomic(4u).fetch_sub(1u);
buf.atomic(0u).fetch_max(100u);
buf.atomic(1u).compare_exchange(17u, 99u);
fbuf.atomic(0u).fetch_sub(-1.f);
// Sub-element: fbuf3.atomic(0u).x.fetch_add(1.f);
// Matrix [col][row]: fbuf2x2.atomic(0u)[1].x.fetch_add(1.f);
// Array / Struct: arr_buf.atomic(0u)[1][2][3].fetch_add(1.f); sbuf.atomic(0u).v.x.fetch_max(1.f);

// Shared memory (vector AtomicRef exposes scalar components only, not whole-vector atomics)
Shared<float4> s{16};
s[thread_x()] = make_float4(1.0f);
s.atomic(0u).x.fetch_add(1.f);
Shared<uint> hist{2u};
hist.atomic(thread_x()).fetch_add(1u);
```

### Control Flow & Sugar

```cpp
// Non-sugar (IfStmtBuilder has else_/operator/, no elif_; elif uses operator* + operator%)
if_(cond, [] {}).else_([] {});
if_(c1, [] {}) * ([] { return c2; }) % [] {} / [] {}; // if / elif / else
switch_(val).case_(1, [] {}).default_([] {});
loop([] { if_(true, break_); });
for (auto v : dynamic_range(count)) {}            // 0..count-1
for (auto v : dynamic_range(begin, end, step)) {} // all three args must share one value type
loop(begin, end, step, [](auto i) {});
Var r = ite(t == 10, 1, 2);

// Sugar (<luisa/dsl/sugar.h>): $T = Var<T>, $ = auto Var
// $constant, $shared, $array, $buffer, $image, $volume, $bindless, $accel
// NOTE: $atomic in sugar.h expands to undefined AtomicVar -> unusable; use .atomic(i).
$if (w.x < 5) {} $elif (w.x > 0) {} $else {};
$loop { $break; };
$while (i > 0u) { i = i / b; };
$switch (x) { $case (1) {}; $default {}; };
$for (i, n) {};
$for (i, 0u, n, 2u) {}; // same value type for begin/end/step
$return(v); $continue; unreachable(); // or unreachable("reason")
```

**Compile-Time vs Runtime Control Flow**: Kernel lambdas execute on the host during `Kernel` creation and `device.compile()`.

| Construct | Evaluated | Emitted in GPU code? | Large counts safe? |
|---|---|---|---|
| C++ `if` / `switch` on host var | Kernel build | No (only taken path) | N/A |
| C++ `for` / `while` on host var | Kernel build | No (unrolled N times) | **No** (AST blowup) |
| `$if` / `$switch` / `if_` / `switch_` | GPU runtime | Yes | Yes |
| `$for` / `$while` / `$loop` / `dynamic_range` | GPU runtime | Yes | Yes |

Use host loops only for tiny fixed unrolling (e.g., 4x4 matrix); use DSL loops for runtime or large bounds.

### IDs, Bindless, RTX, Indirect Dispatch & Debug Hints

```cpp
// IDs: dispatch_id() / dispatch_x(), dispatch_size(), thread_id() / thread_x(),
//      block_id(), block_size(), kernel_id() (indirect dispatch packet index)

// Bindless (kernel)
$float4 v = heap.buffer<float4>(0u).read(0u);
$float4 t = heap.tex2d(1u).read(make_uint2(0u)); // or .sample(uv)

// RTX (syntax.h includes <luisa/dsl/rtx/*.h>)
Var<Ray> ray = make_ray(origin, dir);
Var<SurfaceHit> hit = accel.intersect(ray, {}); // legacy alias: TriangleHit
$if (!hit->miss()) { Float3 c = triangle_interpolate(hit.bary, v0, v1, v2); };

// Indirect Dispatch (<luisa/dsl/dispatch_indirect.h>, <luisa/runtime/dispatch_buffer.h>)
Kernel1D clear = [](Var<IndirectDispatchBuffer> idb) noexcept { idb.set_dispatch_count(16u); };
Kernel1D emplace = [](Var<IndirectDispatchBuffer> idb) noexcept {
    idb.set_kernel(dispatch_x(), make_uint3(64u, 1u, 1u), make_uint3(dispatch_x(), 1u, 1u), dispatch_x());
};
Kernel1D work = [](BufferVar<uint> buf) noexcept {
    set_block_size(64u, 1u, 1u);
    buf.atomic(kernel_id()).fetch_add(dispatch_size().x);
};
auto idb = device.create_indirect_dispatch_buffer(16u);
stream << clear_s(idb).dispatch(1u) << emplace_s(idb).dispatch(16u) << work_s(buf).dispatch(idb) << synchronize();

// Hints & Debug
assume(index >= 0 & index < size); // bitwise & for scalar bools
device_assert(x > 0.0f, "x must be positive");
ULong clk = device_clock();
```

### Warp / Wave Intrinsics & Barriers

Ref: `src/tests/unit/runtime/test_warp.cpp`.

| Category | API |
|---|---|
| Config & Lane | `set_warp_size(32u\|64u)`, `warp_lane_count()`, `warp_lane_id()`, `warp_is_first_active_lane()`, `warp_first_active_lane()` |
| Vote & Ballot | `warp_active_all(p)`, `warp_active_any(p)`, `warp_active_bit_mask(p)` (`UInt4`), `warp_active_count_bits(p)`, `warp_prefix_count_bits(p)` |
| Reduce | `warp_active_sum/product/min/max(v)`, `warp_active_bit_and/or/xor(v)` (int), `warp_active_all_equal(v)` |
| Prefix (excl.) | `warp_prefix_sum(v)`, `warp_prefix_product(v)` (lane `i` gets `0..i-1`) |
| Exchange | `warp_read_lane(v, lane)` (scalar/vec/mat), `warp_read_first_active_lane(v)` |
| Block Barrier | `sync_block()` |

### Coroutine Conventions

- CLI flag (in examples): `--scheduler <state_machine|wavefront|persistent>` after backend arg (default `state_machine`).
- Reserved frame fields: 7 `uint`s (`0..2` `coro_id.xyz`, `3..5` `dispatch_size.xyz`, `6` `target_token`). User fields start at `CoroFrameDesc::reserved_field_count` (7). Do not reintroduce a skip flag (XIR uses unstructured CFG continuations).
- Keep fine-grained suspend topology in rendering examples (coarsening hides wavefront sort/rebuild cost; put coarse variants in separate debug cases). Log `coro.frame().total_size()`, `frame_type()->size()`, field/subroutine/graph node counts.
- Unit tests require explicit backend and exercise all schedulers internally.

### Cooperative Vector Operations

Headers: `<luisa/dsl/coop_vector.h>`, `<luisa/dsl/resource.h>`, `<luisa/dsl/expr.h>`. Test: `src/tests/unit/ast/test_cooperative_vector.cpp`.
Backends: `vk`, `metal4`, `dx` (SM 6.9; requires `DirectXDeviceConfigExt::UseExperimental() == true`).

`CoopRefVecType` (`include/luisa/ast/type.h`): `UINT8`, `INT8`, `UINT32`, `INT32`, `FLOAT16`, `FLOAT32`, `FLOAT8_E4M3`, `FLOAT8_E5M2`.
AST types: `Type::cooperative_vector(elem, n)`, `Type::cooperative_vector_ref(ref_type, n)`, `Type::cooperative_matrix_ref(ref_type, rows, cols)`.

```cpp
CoopVector<float> v{8};                  // thread-local; element access via v[i]
CoopVectorRef vref{CoopRefVecType::FLOAT32, 8}; vref.set_byte_offset(0u);
CoopMatrixRef mref{CoopRefVecType::FLOAT32, 4, 8}; mref.set_byte_offset(0u);

// ByteBuffer / Bindless / Workgroup (pass Expr<CoopVector<T>>{v} for inputs)
auto ld = cooperative_vector_load<float>(byte_buf, vref);
cooperative_vector_store(byte_buf, vref, Expr<CoopVector<float>>{v});
cooperative_vector_accumulate(byte_buf, vref, Expr<CoopVector<float>>{v});
auto sp = cooperative_vector_splat<float>(42.0f, 8u);
auto ci = cooperative_vector_cast<int>(Expr<CoopVector<float>>{v});
auto bl = bindless_cooperative_vector_load<float>(bindless, slot, vref); // or typed_bindless_*
bindless_cooperative_vector_store(bindless, slot, vref, Expr<CoopVector<float>>{v}); // or typed_bindless_*
auto wl = cooperative_vector_workgroup_load(shared_mem, 0u);
cooperative_vector_workgroup_store(shared_mem, 0u, Expr<CoopVector<float>>{v});

// Matrix multiply & outer product
auto y = cooperative_mat_mul_add<float, float>(mat_buf, mref, bias_buf, vref, Expr<CoopVector<float>>{in});
auto z = cooperative_mat_mul<float, float>(mat_buf, mref, Expr<CoopVector<float>>{in});
// Bindless variants: [typed_]bindless_cooperative_mat_mul[_add]<Out, In>(bindless, mat_slot, mref, [bias_slot, vref,] in)
cooperative_outer_product_accumulate(mat_buf, mref, Expr<CoopVector<float>>{v1}, Expr<CoopVector<float>>{v2});

// Element-wise math & integer bitwise
// cooperative_vector_{min,max,clamp,exp,log,tanh,atan,fma}(...)
// cooperative_vector_{bitwise_and,bitwise_or,bitwise_xor,bitwise_not,shift_left,shift_right}(...)
```

---

## AST: Usage Markers, CallExpr Marking, and AST-to-XIR Lowering

For manual `FunctionBuilder` construction, see `.agents/skills/ast/SKILL.md`.

### Usage Marking (`include/luisa/ast/usage.h`, `src/ast/expression.cpp`, `src/ast/function_builder.cpp`)

- `Usage : uint32_t` (`NONE=0`, `READ=1`, `WRITE=2`, `READ_WRITE=3`), OR-accumulated over a variable's lifetime.
- **Two-layer cache**: `Expression::mark(u)` skips forwarding when `(_usage | u) == _usage` (idempotent). `RefExpr::_mark(u)` forwards to `FunctionBuilder::mark_variable_usage(uid, u)` only when `FunctionBuilder::current() == builder()`. Query via `Function[Builder]::variable_usage(uid)`.
- **`CallExpr::_mark()` rules**:
  - **Default builtin** (`is_builtin_operation(op)` = not `CUSTOM`/`EXTERNAL`): all args `READ`.
  - **Write-style builtins**: arg `0` = `WRITE`, args `1..N-1` = `READ`. Includes buffer/byte-buffer/bindless/texture writes, RT instance setters, ray-query commit/terminate/proceed, gradient marker/accumulate, all atomics (`AtomicRefNode::operate()` puts target in arg 0), indirect dispatch setters, cooperative vector store/accumulate/outer-product/workgroup-store, `MBARRIER_INIT`, `MBARRIER_ARRIVE_EXPECT_TX`.
  - **Special builtins**:
    - `PACK(value, buffer<uint>, offset)`: arg `1` = `WRITE`, args `0, 2` = `READ`. (`UNPACK`: default all `READ`.)
    - `CLUSTER_LAUNCH_CONTROL_TRY_CANCEL[_MULTICAST]`: arg `0` = `WRITE`, arg `1` = `READ_WRITE`.
    - `MBARRIER_TRY_WAIT_PARITY`: arg `0` = `READ_WRITE`, rest `READ`.
    - `ASYNC_COPY(scope, dst, ...)`: arg `0` = `READ`, arg `1` = `WRITE`, rest `READ`.
  - **External calls**: apply `ExternalFunction::argument_usages()[i]` per arg.
  - **Custom callables**: propagate `custom().variable_usage(arg.uid())` for reference, resource, and opaque-custom args; value args are `READ`.

### AST-to-XIR Conventions (`src/xir/translators/ast2xir.cpp`)

- **External calls**: cache by `ExternalFunction::hash()`, preserve name/return type (including `void`). Non-resource `READ`/`NONE` -> XIR value; `WRITE` or opaque custom -> XIR reference (operand must be lvalue); resources stay XIR resources. Custom callable opaque-custom args lower as references.
- **IDs**: `TypeIDExpr` -> `uint64(0)`; `StringIDExpr` -> 64-bit `luisa::hash_value`.
- **Metal4 AIR externals**: emitted as exact LLVM declarations; definitions must come from `ShaderOption::native_include` (IR/bitcode). CodeGen validates target/layout/ABI/address-space/alignment and links before O2 + LLVM-14 downgrade. Values use register ABI, refs use generic pointers, no hidden state params; mismatch fails shader creation (no MSL fallback). AOT loaders skip AST-to-XIR. Separate from legacy `metal` MSL backend.
- **Raster stages**: `Function::Tag::RASTER_STAGE` doesn't distinguish vertex/fragment—caller sets `AST2XIRConfig::raster_stage`. Arg `0` is stage payload (`AppData`, a positional vertex structure, or the vertex return); remaining args are shared host root ABI (never reorder). Preserve member attributes (`LUISA_RASTER_VARYING_INTERPOLATION` sets member 0 as position and stores per-member interpolation on the shared `Type *` across both stages). Zip `arguments()` with full `bound_arguments()` (may contain `monostate` in-place). Builtins: `raster_object_id()` (`uint`), `raster_barycentrics()` (`float3`), `raster_is_front_face()` (`bool`, fragment-only), `raster_base_instance()` (`uint`, vertex-only), `raster_discard()`. `DDX`/`DDY` are fragment-only. A void fragment stage requires a depth/stencil attachment. Omitting depth output preserves interpolated depth. Explicit `raster_set_z_depth*` must cover every non-discard return.
- Query `dsl_raster_jit` for DSL compilation. Native XIR accepts `AppData` and ordinary `LUISA_STRUCT` inputs in Position, Normal, Tangent, Color, UV0 order. Match each field to its mesh format by numeric type and width.
- **Bindless & Ray Query**: normalize `TYPED_[UNIFORM_]BINDLESS_*` to ordinary XIR bindless `Resource{Query,Read,Write}Op`. Direct ray-query ops require query lvalue as arg 0. `RAY_QUERY_PROCEED(q)` lowers to `RAY_QUERY_OBJECT_PROCEED(q)` + `RAY_QUERY_OBJECT_IS_TERMINATED(q)` + `UNARY_BIT_NOT`. Top-level `RAY_TRACING_QUERY_{ALL,ANY}` (+ motion) create fresh mutable state—never CSE or hoist.
- **PACK/UNPACK**: `PACK(val, buf<uint>, off) -> void`, `UNPACK(buf<uint>, off) -> val` (reject resources/opaque custom). Wrap `val` in >=4B aligned 1-member struct, bitcast to `array<uint, sizeof/4>`, emit sequential word ops. Zero-init padding before bitcast (prevents LLVM poison; `{bool x4}` is 4B, not `<4 x i1>`; `float3` is 16B).

### AST Files of Record & Modifications

- Core: `include/luisa/ast/{usage,expression,function_builder,op}.h`, `src/ast/{expression,function_builder,op,function,atomic_ref_node}.cpp`, `src/xir/translators/ast2xir.cpp`.
- Regressions: `src/tests/unit/xir/test_{ast_pack_usage,ast_external_lowering,xir_pass_reconstruct_ray_query_loop}.cpp`, `src/tests/unit/ast/test_bindless_write_usage.cpp`, `src/tests/integration/runtime/test_metal_xir_air_typed_bindless.cpp`.
- Adding a write-style `CallOp`: add to `CallExpr::_mark()` switch (or dedicated case if dst != arg 0). Changing external lowering: update declaration + call operand together and run `unit_xir`. When adding expressions/statements/`CallOp`s, audit enum, builder, usage marking, hashing, visitors, validation, serialization, and backends.

---

## Runtime API: Context, Device, Stream, Resources, Ray Tracing, Rasterization & DirectStorage

### Context, Device, Stream & Events

```cpp
#include <luisa/runtime/{context,device,stream,event}.h>
Context ctx{argv[0]}; // or Context{argv[0], data_dir}
// ctx.installed_backends(), ctx.backend_device_names(b), ctx.create_default_device()
DeviceConfig cfg{.device_index = 0, .inqueue_buffer_limit = false};
Device device = ctx.create_device("cuda", &cfg, /*validation=*/true); // dx|vk|cuda|metal|metal4|hip|fallback
// device.backend_name(), device.compute_warp_size()

Stream compute = device.create_stream(StreamTag::COMPUTE);
Stream graphics = device.create_stream(StreamTag::GRAPHICS);
compute.set_name("compute");

Event evt = device.create_event();
TimelineEvent tl = device.create_timeline_event();
compute << shader().dispatch(w, h) << evt.signal();
graphics << evt.wait() << swapchain.present(img);
// Triple buffering: if (frame >= 3) tl.synchronize(frame - 2); stream << ... << tl.signal(++frame);
```

**Submission boundaries** (`src/runtime/stream.cpp`): `copy_*()` and `.dispatch()` only build commands. `Stream::operator<<` returns a `Stream::Delegate` that batches chained commands and commits in its destructor (at semicolon). Events and `synchronize()` flush pending commands first; `commit()` flushes without sync; empty lists are skipped. Keeping a `Delegate` alive defers submission and extends borrowed-host-pointer lifetime requirements.

### Resources, Buffers & SAFE Build Mode

```cpp
Buffer<float> buf = device.create_buffer<float>(1024); // view: buf.view(off, count), .as<float>()
ByteBuffer bb = device.create_byte_buffer(size_bytes);
Image<float> img = device.create_image<float>(PixelStorage::FLOAT4, w, h, mips, /*simultaneous=*/false);
Volume<float> vol = device.create_volume<float>(PixelStorage::FLOAT4, w, h, d);
BindlessArray heap = device.create_bindless_array(65536);
IndirectDispatchBuffer idb = device.create_indirect_dispatch_buffer(cap);
```

- **Host upload/download lifetime**: `BufferUploadCommand`/`BufferDownloadCommand` store raw pointers (`rhi/command.h`). Uncommitted `CommandList` sources must remain valid until dispatch. On DX/VK/CUDA, direct buffer uploads synchronously copy into backend staging during dispatch, so `stream << dst.view().copy_from(luisa::span{staging});` lets `staging` be reused immediately—do **not** generalize this to other backends, textures, custom commands, or uncommitted lists. Downloads are async: keep destination alive and untouched until `synchronize()` or an ordered completion callback.
- **SAFE build mode** (`LUISA_ENABLE_SAFE_MODE` / CMake `LUISA_COMPUTE_ENABLE_SAFE_MODE` / xmake `lc_safe_mode`): disables raw-pointer overloads (`copy_{from,to}(void*)`) on `Buffer`/`BufferView` and `Buffer::copy_{from,to}(BufferView/ByteBufferView)`. **Always use `luisa::span` for host transfers and `.view()` for buffer-to-buffer copies**:
  ```cpp
  stream << buf.copy_from(luisa::span{host_vec}) << buf.copy_to(luisa::span{host_vec});
  stream << dst.view().copy_from(src); // SAFE-compatible; NOT dst.copy_from(src.view())
  ```
- **Sparse Images/Volumes/Buffers**: mip count `0` = full chain (clamped). Map/unmap/copy regions validate nonzero counts and no-wrap ranges against the selected mip's **ceil-divided** tile grid (clipping the final partial tile to mip extent; buffer copies must cover clipped texels). Sparse heaps must come from the same `DeviceInterface`.

### BindlessArray & Swapchain

```cpp
heap.emplace_on_update(slot, buffer);
heap.emplace_on_update(slot, image, Sampler::linear_linear_mirror());
stream << heap.update() << synchronize();

Swapchain sc = device.create_swapchain(stream, SwapchainOption{
    .display = win.native_display(), .window = win.native_handle(),
    .size = res, .wants_hdr = false, .wants_vsync = true, .back_buffer_count = 3});
stream << sc.present(image);
```

iOS: keep using `Window` -> `Swapchain`; host installs `Window::set_native_handle_provider(...)`, posts input via `post_native_{mouse_button,cursor_position,key,scroll,window_size}_event` (`include/luisa/gui/window.h`; no touch API) drained by `Window::poll_events()`, and clears the provider only after destroying all windows.

### Ray Tracing & Motion Instances

```cpp
#include <luisa/runtime/rtx/{accel,mesh,curve,motion_instance}.h>
Mesh mesh = device.create_mesh(vbuf, tbuf);
Curve curve = device.create_curve(CurveBasis::CUBIC_BSPLINE, cp_buf, seg_buf);
Accel accel = device.create_accel(AccelOption{.allow_update = true});
accel.emplace_back(mesh, transform, visibility_mask);
stream << mesh.build() << accel.build() << accel.update_instance_buffer();

// Motion instance
auto moving = device.create_motion_instance(mesh, AccelMotionOption{.mode = AccelMotionMode::MATRIX, .keyframe_count = 2u});
moving.set_keyframes(luisa::span{keyframes});
accel.emplace_back(moving);
stream << mesh.build() << moving.build() << accel.build();
```

Metal4 queries (return `"true"`/`"false"`): `device.query("metal_motion_blur")`, `device.query("metal4_component_motion")` (Apple9-only SRT), `device.query("metal4_address_driven_acceleration_structures")` (MTL4 encoder vs compat build).

### Rasterization

```cpp
#include <luisa/runtime/raster/{depth_buffer,raster_scene,raster_shader}.h>
DepthBuffer depth = device.create_depth_buffer(DepthFormat::D32S8A24, size); // clear() zeroes stencil too
auto rs = device.compile(raster_kernel, mesh_format);
VertexBufferView vbs{vbuf};
luisa::vector<RasterMesh> meshes;
meshes.emplace_back(luisa::span<VertexBufferView const>{&vbs, 1u}, ibuf.view(),
                    instance_count, object_id, vertex_offset, base_instance);
// Stencil: fill RasterState::stencil_state (StencilState + front/back StencilFaceOp, masks, reference)
// Depth-only: void fragment calling raster_set_z_depth*, pass &depth with no color targets
stream << depth.clear(1.0f)
       << std::move(rs(args...)).draw(std::move(meshes), mesh_format, Viewport{0, 0, w, h}, state, &depth);
```

Notes: `base_instance` feeds `raster_base_instance()` and shifts instance ID on DX12/VK/Metal4. On Metal4, `D24S8` transparently maps to `D32S8A24` with a warning when unsupported; shader-written stencil ref and conservative rasterization are not in the Metal4 AIR contract.

### CommandList & Deferred Destruction

```cpp
CommandList list = CommandList::create(1u, 1u); // (commands, callbacks) reserve
list << kernel.dispatch(w, h) << buf.copy_to(luisa::span{host});
list.add_callback([old = std::move(old)]() mutable { old = {}; });
stream << list.commit();
// Direct form: stream << kernel.dispatch(n) << [out = std::move(out)] {};
```

- Prefer batching into one `CommandList` + single commit/sync. Non-empty uncommitted lists assert on destruction; call `clear()` to discard (cannot cancel already-committed batches).
- **Deferred destruction**: dropping the last frontend `Resource` handle calls `destroy_*` immediately (GPU UAF if in flight). Capturing by move into a stream/`CommandList::add_callback` lambda destroys it on the backend callback thread once GPU-idle.
- Callback rules: runs on a backend thread (never submit/sync the same stream -> deadlock); on `Stream::Delegate` (`stream << ...` chaining) a callback closes the current batch (subsequent commands start a new submission), whereas `CommandList::add_callback` callbacks run once after the whole committed list's commands complete (recording position does not split the list); `add_dtor_callback` runs at **commit**, not GPU completion (host temporaries only); bound in-flight queue depth with events/syncs.

### Native Shader Injection (`NativeShaderExt`)

`#include <luisa/backends/ext/native_shader_ext.h>` (`device.extension<NativeShaderExt>()`, `nullptr` if unsupported; compute & JIT only).

```cpp
NativeShaderCompileInfo info{.language = NativeShaderLanguage::HLSL, .source = src,
                             .entry_point = "CSMain", .push_constant_size = 8u};
auto res = ext->compile(info); // check res.ok() / res.error
NativeShader shader{*ext, ext->load(res)};
auto launcher = shader.launcher();
launcher.add_buffer_by_index(0u, a.view(), Usage::READ)
        .add_buffer_by_index(1u, b.view(), Usage::WRITE)
        .add_uniform(scale);
stream << std::move(launcher).build(thread_count) << synchronize();
```

- **Languages**: `dx` = `HLSL`->DXIL; `vk` = `GLSL`->SPIR-V & `HLSL`->SPIR-V; `cuda` = `CUDA_NVRTC`->PTX. Others fail closed.
- **Bindings**: buffers & uniform blocks only (textures/samplers/accels rejected by `load()`). Prefer `add_buffer_by_index` (on DX `t0`/`b0` collide). Uniforms map to DX `register(b0)` root constants / VK push constants.
- **CUDA**: `__global__` signature defines bindings—pointer params = buffers in order (`const T*` read-only, `T*` writable), non-pointer params = `add_uniform` values in order. Mark `extern "C"`; specify `block_size` or `__launch_bounds__(N)`. Default `entry_point = "main"` requires a single `__global__`.
- **Usage & validation**: accurate `Usage` drives reorder/barriers (wrong `READ` on UAV = race). `launcher.validate()` checks contracts (`build()` asserts); block size must match reflected `[numthreads]`/`local_size_*`. Ref: `src/tests/integration/runtime/test_native_shader.cpp`.

### Direct Storage (`src/runtime`)

First-class runtime API—not an extension (`DStorageExt` is removed). Uses dedicated `DStorageStream` and `DStorageCommandList` (never convertible to `Stream` / `CommandList`).
Headers: `<luisa/runtime/dstorage.h>` (includes `dstorage_stream.h`, `dstorage_command_list.h`, `rhi/dstorage.h`, `rhi/dstorage_command.h`, `rhi/dstorage_write_plan.h`). Impl: `src/runtime/{dstorage,dstorage_stream,dstorage_command_list}.cpp`, `src/runtime/rhi/dstorage.cpp`.

```cpp
#include <luisa/runtime/dstorage.h>

// 1. Optional device config (call BEFORE first create_dstorage_stream) + capability probe
(void)device.configure_dstorage(DStorageConfig{.staging_buffer_size = 64ull << 20});
auto caps = device.query_dstorage_capabilities();
if (!caps.supports_upload) { return; }

// 2. One stream per direction (Upload = reads, Download = writes)
DStorageStream up = device.create_dstorage_stream(DStorageStreamOption{
    .source = DStorageStreamSource::FileSource, // FileSource | MemorySource | AnySource
    .type = DStorageStreamType::Upload});
DStorageStream dn = device.create_dstorage_stream(DStorageStreamOption{
    .type = DStorageStreamType::Download, // requires caps.supports_download
    .download_file_io_mode = DStorageFileIOMode::Auto});

// 3. Upload (file/host -> device)
DStorageFile in = device.open_dstorage_file("data.bin"); // read-only; empty file -> invalid
if (!in) { return; }
auto buf = device.create_buffer<uint8_t>(in.size_bytes());
up << in.copy_to(buf) << synchronize();

// 4. Download (device -> fixed file view, growing file, append, host memory)
DStorageFile out = device.create_dstorage_file("out.bin", buf.size_bytes());
dn << DStorageDeviceView{buf}.copy_to(out.view()) << synchronize(); // fixed write

DStorageFile grow = device.create_dstorage_file("grow.bin", 0u); // 0-byte valid for grow/append
dn << grow.copy_from(4096u, DStorageDeviceView{buf}) << synchronize(); // reserves & zero-fills gap
auto [cmd, receipt] = grow.append_from(DStorageDeviceView{buf});
dn << std::move(cmd) << synchronize();
// After sync/event: receipt->complete(), receipt->offset_bytes(), receipt->committed_size()
```

#### Device Entry Points (`include/luisa/runtime/device.h`, `src/runtime/dstorage.cpp`)

| Method | Behavior & Constraints |
|---|---|
| `configure_dstorage(DStorageConfig)` | Sets `staging_buffer_size`, `supports_hdd`, `io_threads`, `disable_gpu_decompression`, `native_io`. Call before first stream. |
| `query_dstorage_capabilities()` | Returns `DStorageCapabilities` (`supports_upload`, `supports_download`, `supported_compressions`, `supports_host_allocation`, `supports_{zero_copy,external}_host_download`, `supports_sparse_{texture,download}`, `supports_multi_subresource[_download]`, `supports_upload_host_staged_io`, `supports_native_file_{upload,download}`, `{upload,download}_hardware_direct_io`, `supports_device_registration`, `supports_host_image_copy`, alignments, staging budgets). |
| `create_dstorage_stream(opt)` | Fails closed (`LUISA_ERROR`) if direction unsupported or `dstorage_stream_option_error(opt, caps)` fails. |
| `open_dstorage_file(path)` | Legacy read-only open; rejects empty files (returns invalid `DStorageFile`). |
| `open_dstorage_file(path, opt)` | `DStorageFileOpenOption{sequential_access, bypass_os_cache, allow_full_mmap, access, growth_quantum_bytes}`. **Granted access is authoritative**: closes handle and returns invalid if backend grant doesn't cover `opt.access`. |
| `create_dstorage_file(path, size, opt)` | Writable (`WriteOnly`/`ReadWrite`); `size == 0` valid. `DStorageFileCreateOption{sequential_access, bypass_os_cache, preallocate, growth_quantum_bytes}`. |
| `pin_dstorage_memory(void*, n)` / `(const void*, n)` | Returns pinned `DStorageFile`: mutable pin = `Bidirectional`/`ReadWrite` (upload + download); `const` pin = `Upload`/`ReadOnly` (upload-only; write asserts). |
| `allocate_dstorage_host_memory(n, opt)` | Backend DMA memory (`DStorageHostMemory`, gated by `supports_host_allocation`). `DStorageHostMemoryOption{write_combined, gpu_read_only, usage=Upload\|Download\|Bidirectional}`. |
| `supports_dstorage_compression(alg)` / `dstorage_compress(...)` / `create_dstorage_compressor(alg, qual, threads)` | Probe + one-shot or reusable zero-alloc `DStorageCompressor` (single-threaded per instance; falls back to `DefaultDStorageCompressor`). |
| `query_dstorage_file_info(file)` | Returns `DStorageFileInfo` (overlays authoritative `DStorageFileControl` logical state + backend route/alignments). OS files only—do not call on pinned memory. |
| `register_dstorage_buffer(Buffer<T>)` | Returns RAII `DStorageBufferRegistration<T>` (CUDA); returns invalid if `!caps.supports_device_registration`. |

#### Streams, Command Lists, Ordering & Telemetry (`dstorage_stream.cpp`, `dstorage_command_list.cpp`)

- **Strict single-direction streams**: `Upload` accepts only `DStorageRead[Batch]Command`; `Download` accepts only `DStorageWrite[Batch]Command`. Mixing directions triggers `LUISA_ERROR` in `DStorageStream::_dispatch`. Order across streams via `Event`/`TimelineEvent` `signal()`/`wait()` or `synchronize()` (CUDA `Event` requires a Vulkan ICD for the same GPU; use `synchronize()` otherwise).
- **`DStorageCommandList`**: closed variant `DStorageCommand` (`Read`, `ReadBatch`, `Write`, `WriteBatch`). Record with `<<` / `add_range` / `add_callback`, submit via `stream << list.commit()`. Non-empty uncommitted destructor asserts (call `clear()` to discard). Completion callbacks close the preceding batch on `DStorageStream::Delegate`. (`prepend_callback` is accepted post-commit for runtime bookkeeping.)
- **`DStorageStream` methods**: `type()`, `synchronize()`, `set_log_callback()`, `set_error_callback(cb)`, `poll_last_error()`, `cancel_requests(mask, value)`, `query_queue_status()` -> `DStorageQueueStatus{pending_requests, available_slots, pending_bytes}`, `query_info()` -> `DStorageStreamInfo`.
- **Errors**: installing `set_error_callback` makes recoverable I/O/decompression/cancellation and dispatch-time planner/sparse-layout rejections non-fatal (`DStorageErrorRecord{code, failure_count, native_error_code, cancellation_tag, message}`); without one, failures are fatal `LUISA_ERROR`. Wrong-direction stream dispatches stay fatal.
- **Counters**: test `dstorage_counter_is_reported(info, DStorageCounterField::...)` before reading `DStorageStreamCounters`; zero without its validity bit means unreported.

#### Reads, Writes, Batches, Growth & Textures

- **Reads (`DStorageFile` / `DStorageFileView` / `DStorageHostMemory`)**: `.copy_to(buf|img|vol|subregion|ptr|span, [layout,] [compression])`, `.copy_to_mips(tex, first, count, layout, compression)`, `.copy_to_tiles(sparse_tex, tile_off, tile_cnt, mip, compression)`. Buffer/memory reads clamp to view size. Compressed reads are indivisible blobs (no slicing).
- **Writes (`DStorageDeviceView`)**: construct from buffer/view, texture/sub-region (+ `DStorageTextureLayout`), `DStorageDeviceView::mips(...)`, or `DStorageDeviceView::tiles(...)`. Options: `set_texture_download_mode(Auto|GpuReadback|HostImageCopy)`, `set_flush_on_completion(bool)` (explicit `fsync`/`FlushFileBuffers`).
  - **Fixed** (`device_view.copy_to(file.view()|host_mem|ptr|span)` or `host_mem.copy_from(device_view)`): never grows; rejects short destinations. Raw `void*` dst must stay alive/untouched until completion.
  - **Growing / Append** (OS file only, not pinned memory): `file.copy_from([offset,] device_view)` / `device_view.copy_to(file)` reserves `max(frontier, end)`, zero-fills newly exposed gaps, and advances `file.size_bytes()` on commit (`reserved_size_bytes()` is the frontier, unreadable until committed). `file.append_from(device_view)` returns `DStorageAppendRequest{command, receipt}`. Growth failure poisons `file.growth_failed()` (committed prefix remains valid).
  - **Lifetime**: commands retain shared `DStorageFileControl`, so destroying `DStorageFile` wrappers right after dispatch is safe. Close writable `DStorageFile` handles before reading via OS APIs (Windows refuses concurrent opens). Views are immutable snapshots of committed bounds.
- **Batches**: `DStorageReadBatchBuilder` (`add`, `add_mips`, `add_tiles`, `set_unordered`, `set_flags`, `set_tag`, `build()`) and `DStorageWriteBatchBuilder` (`add`, `add_positioned`, `add_fixed`, `add_memory`, `add_raw`, `add_append` -> `shared_ptr<DStorageAppendReceipt>`, `set_unordered`, `set_flush_on_completion`, `set_tag`, `build()`). `set_unordered()` requires pairwise-disjoint destinations.
- **Texture layout & sparse tiles**: `DStorageTextureLayout::RowPitchAligned256` (default, D3D12 zero-copy pitch), `Tight`, `Custom` (`row_pitch_bytes`/`slice_pitch_bytes`, 0 = tight). Download padding is always zero. Helpers (`rhi/dstorage_command.h`): `dstorage_texture_row_pitch`, `dstorage_texture_tight_row_pitch`, `dstorage_texture_row_count`, `dstorage_texture_source_size`, `dstorage_multi_subresource_source_size`, `dstorage_texture_block_size` (BC/ASTC), `dstorage_image_transfer_granularity_is_legal`. Sparse tile download packs x-fastest then y then z at `sparse_layout().tile_size_bytes` (64 KiB DX, driver-reported VK—never hardcode 64 KiB), no header, not cross-backend; all tiles must be mapped/resident beforehand (unmapped = error).

#### Backend Support, Knobs & Tests

| Backend | Upload | Download | Sparse DL | Host Dst |
|---|---|---|---|---|
| `dx` | Host-staged software uploader (`ReadFile`/mmap + D3D12 COPY queue; no DLL needed, rejects `Native`) | D3D12 COPY queue + Win32 (no DLL needed) | Yes (64 KiB) | Owned readback + zero-copy/external + staged |
| `vk` | Host-staged transfer queue | Readback ring + worker | Yes (driver tile) | Owned host-visible / imported |
| `cuda` | `Auto` mmap/pin/positional (+nvCOMP); opt-in `HostStaged` ring (uncompressed only, lazy on `Auto`) | Staged D2H ring + positional writes | No | `cuMemHostAlloc` + staged |
| `metal` | MTLIO | No | No | - |

- `supports_native_file_{upload,download}` and `{upload,download}_hardware_direct_io` are `false` on all current backends; forcing `Native` or `require_hardware_direct_io` fails closed at `create_dstorage_stream`. Forced upload `HostStaged` requires `supports_upload_host_staged_io` (VK/CUDA/DX all report it; DX upload is host-staged in all modes and rejects `Native`; CUDA `HostStaged` rejects compressed/sparse reads).
- Stream geometry knobs (preferred over env vars): `staging_buffer_size`, `download_{staging_buffer_size,ring_slots,chunk_size,queue_capacity}`, `page_aligned_io`, `DStorageConfig::io_threads`.
- Diagnostic env vars: `LUISA_VK_DSTORAGE_{DIRECT,HOST_MARKER,HOST_IMPORT,STAGING_MEM,SLOT_KB,RING_SLOTS,COPY_THREADS,PARALLEL_KB,SYNC_SPIN_US,FAULT_STAGE}`, `LUISA_CUDA_DSTORAGE_FILE_REGISTER` (`auto|1|0`; `auto` disables on WSL2), `LUISA_DX_DSTORAGE_{HOST_DELAY_MS,IO_DELAY_MS,IO_DELAY_FILE,FAULT_STAGE}`, `LUISA_<DX|VK|CUDA>_DSTORAGE_{SCHEDULE=serial,DELAY_US}`.
- Refs: `tutorials/12_dstorage/main.cpp`, `src/tests/integration/runtime/test_dstorage{,_download}.cpp` (`--validation`), `src/tests/unit/runtime/test_dstorage_*.cpp`, `src/tests/benchmark/benchmark_dstorage.cpp`.

### Runtime Key Headers

| Header | Types |
|---|---|
| `luisa/runtime/{context,device,stream,event}.h` | `Context`, `Device`, `Stream`, `Event`, `TimelineEvent` |
| `luisa/runtime/{buffer,image,volume,swapchain,bindless_array,dispatch_buffer,command_list}.h` | Core GPU resources & `CommandList` |
| `luisa/runtime/rtx/{accel,mesh,curve,motion_instance,ray}.h` | Ray tracing resources & hits |
| `luisa/runtime/raster/{depth_buffer,raster_shader,raster_scene}.h` | `DepthBuffer`, `RasterShader`, `RasterMesh`, `VertexBufferView` |
| `luisa/runtime/{dstorage,dstorage_stream,dstorage_command_list}.h` | `DStorageStream`, `DStorageCommandList`, `DStorageFile[View]`, `DStorageHostMemory`, `DStorageDeviceView`, batch builders, `DStorageBufferRegistration` |
| `luisa/runtime/rhi/{dstorage,dstorage_command,dstorage_write_plan}.h` | Options, capabilities, info/error records, command variants, layout helpers |
| `luisa/backends/ext/native_shader_ext.h` | `NativeShaderExt`, `NativeShader`, `NativeShaderLauncher` |

---

## VSTL (`include/luisa/vstl/`)

Aliases to `luisa::`: `vstd::vector`, `fixed_vector`, `span`, `string_view`, `function` (`move_only_function`), `shared_ptr`, `spin_mutex`, `unordered_map/set`. `vstd::string`/`wstring` use `luisa::allocator`.

```cpp
// Vector helpers (<vstl/vector.h>)
vstd::push_back_func(vec, n, [&](size_t i) { return i * 2; });
vstd::push_back_all(vec, span_or_init_list_or_ptr_n);

// HashMap (<vstl/hash_map.h>): power-of-2, dense array + per-bucket SmallTreeMap; V=void = HashSet
vstd::HashMap<K, V> map(cap);
auto [idx, ok] = map.try_emplace(k, args...); // force_emplace overwrites; emplace = try_emplace().first
if (auto idx = map.find(k)) { idx.key(); idx.value(); } // V=void: idx.Get(), *idx, idx->
map.remove(k); // or remove(idx/it), clear(), reserve(n), size(), empty(), capacity()
for (auto &kv : map) {} // lvalue: NodePair&; std::move(map): MoveNodePair&&

// ArenaHashMap (<vstl/arena_hash_map.h>): trivially destructible K/V only; NO remove/erase
vstd::ArenaHashMap<Arena, K, V> amap(cap, std::move(arena));

// Pool (<vstl/pool.h>): noCheckBeforeDispose defaults to is_trivially_destructible_v<T>
vstd::Pool<T> pool(init_cap, /*init=*/true);
T *o = pool.create(args...); // create_lock(mtx, ...), destroy(o), destroy_lock, destroy_all()
// Pool<T, false> tracks live objects: for (T *x : pool.iterator()) {}

// Queues (<vstl/lockfree_array_queue.h>)
vstd::LockFreeArrayQueue<T> lfq(cap); // enqueue, try_push, dequeue, pop(&dst), try_pop, reserve, length
vstd::SingleThreadArrayQueue<T> stq(cap); // SPSC: enqueue()->T*, front(), dequeue, pop, pop_discard

// StackAllocator (<vstl/stack_allocator.h>)
vstd::DefaultMallocVisitor vis;
vstd::StackAllocator alloc(cap, &vis, 1.5); // allocate(sz[, align]) -> {handle, offset}, allocate_memory<T>(), clear, dispose

// Smart pointers (<vstl/unique_ptr.h>): calls Dispose() if T derives from IDisposable
auto up = vstd::make_unique<T>(args...); // create_unique(raw), make_shared, create_shared

// Variant, Optional, StackObject (<vstl/meta_lib.h>)
vstd::variant<int, float> v = 42; // index(), is_type_of<T>(), get<0>(), try_get<T>(), force_get<T>()
v.visit([&](auto &x) {}); v.multi_visit(f1, f2); v.visit_or(fallback, f); v.reset_as<int>(1);
vstd::StackObject<T, false> so; so.create(args...); so.destroy(); // vstd::optional<T> = StackObject<T, true>

// Strings (<vstl/{vstring,string_builder,string_utility}.h>)
vstd::string s = vstd::to_string(42); vstd::to_string(val, s); // or s += vstd::to_string(val)
vstd::StringBuilder sb; sb.append("hi"); vstd::to_string(42, sb); auto sv = sb.view(); // NOTE: sb << 42 appends char(42)='*'!
// StringUtil: split(s, ','), to_lower, to_upper, to_base64/from_base64, to_hex_string

// Hash, Compare, FuncRef (<vstl/{hash,compare,functional}.h>)
// vstd::hash<T>, vstd::Hash::binary_hash (XXH3 64-bit), vstd::compare<T> (memcmp for non-arith/enum)
vstd::FuncRef<void(int)> cb = vstd::make_func_ref(lambda);

// Ranges (<vstl/ranges.h>): one-shot; chain via range_linker (no operator|)
auto r = vstd::range_linker{vstd::make_ite_range(c), vstd::filter_range{std::move(pred)}, vstd::transform_range{std::move(fn)}};
// vstd::range([begin,] end[, step]), ptr_range(p, n), make_ite_range(c) (or rvalue ite_range), .i_range() member

// Misc: vstd::scope_exit(fn), KILL_COPY_CONSTRUCT/KILL_MOVE_CONSTRUCT (<vstl/memory.h>),
// VSTD_TRIVIAL_COMPARABLE(T), vengine_{malloc,realloc,free,new,new_array,delete},
// vstd::Guid (<vstl/v_guid.h>), vstd::MD5 (<vstl/md5.h>)
```

---

## Core Library (`include/luisa/core/`)

Refs: `src/tests/unit/core/*.cpp`.

### Traits, Types & Mathematics

- **`<core/basic_traits.h>`**: `always_false_v`/`always_true_v`; `is_{integral,boolean,floating_point,signed,unsigned,scalar,basic}_v`; `is_vector[2/3/4]_v`, `is_{boolean,floating_point,integral,signed_integral,unsigned_integral}_vector_v`, `is_vector_same_dimension_v`; `is_matrix[2/3/4]_v`; `is_*_or_vector_v`; `vector_element_t`, `matrix_element_t`, `vector_dimension_v`, `matrix_dimension_v`, `to_underlying`.
- **`<core/basic_types.h>`**: scalars `byte`, `ubyte`, `ushort`, `uint`, `ulong`, `slong`, `half`; vectors `2/3/4` for all scalars; matrices `2x2/3x3/4x4` for `float`/`double`/`half` (default = identity, `eye(s)`, `fill(s)`, column-major `m[col][row]`); `T::zero()/one()`; component-wise ops, comparisons -> bool vector, `any/all/none`; `make_float2/3/4(...)`, `make_float2x2/3x3/4x4(...)` (scalar diag, column-major scalars, or column vectors).
- **`<core/mathematics.h>`**: `next_pow2`, `fract`, `radians`, `degrees`, trig/math (`sin/cos/sqrt/abs/floor/ceil/min/max/pow/atan2/fmod/isnan/isinf`), `dot`, `length`, `distance`, `normalize`, `cross`, `transpose`, `inverse`, `determinant`, `translation`/`scaling`/`rotation`, `select(false_v, true_v, cond)`, `lerp`, `clamp`, `sign`, `fma`; `luisa::constants::{pi, pi_over_two, pi_over_four, inv_pi, two_over_pi, sqrt_two, inv_sqrt_two, one_minus_epsilon}`.

### Binary I/O, Blobs, Allocators, Clock & DynamicModule

```cpp
// BinaryFileStream (<core/binary_file_stream.h>) — prefer over std::ifstream
luisa::BinaryFileStream fs("file.bin"); // valid(), length(), pos(), set_pos(n), read(span<std::byte>), close()

// BinaryBlob (<core/binary_io.h>): owning ptr + disposer (no release(); disposer always runs in ~BinaryBlob)
luisa::BinaryBlob bb{ptr, size, [](void *p) { ::operator delete(p); }}; // data(), size(), empty(), span cast

// Blob & BlobArena (<core/blob.h>): NEVER zero-initializes (use zero()/fill()/resize(n, v))
// Modes: DefaultBlob<Align=16> (luisa::Blob<>), ArenaBlob<Align=16>, FixedBlob<N, Align=16> (inline, asserts > N)
luisa::Blob<> b(1024); b.reserve(4096); b.resize(2048); std::byte *p = b.enlarge_by(64);
b.append(src, n); b.assign(src, n); b.clear(); b.reset(); b.span(); b.subspan(8, 16); b.as_span<float>();
luisa::BlobArena arena; // lazy 64 KiB blocks, NOT thread-safe; reset() rewinds slabs, release() frees
luisa::ArenaBlob<> ab{arena, 256}; // or bind_arena(arena)

// Clock (<core/clock.h>): Clock c; c.tic(); double ms = c.toc(); (cumulative)
// DynamicModule (<core/dynamic_module.h>): load([dir,] name), load_exact(path), handle(), address(), function<Fn>(), release(), add/remove_search_path()
// FirstFit (<core/first_fit.h>): FirstFit(sz, align), allocate(), allocate_best_fit(), free(), dump_free_list()
// Pool (<core/pool.h>): luisa::Pool<T, thread_safe=true> -> allocate/deallocate, create(args...)/destroy
```

### Logging & No-Exception Policy

- **`<core/logging.h>`**: `log_level_{verbose,info,warning,error}()`, `log_flush()`, `LUISA_{VERBOSE,INFO,WARNING}[_WITH_LOCATION](fmt, ...)` (fmt syntax: `{}`, `{:x}`, `{:b}`, `{:e}`, `{:.2f}`).
- **No C++ exceptions**:
  - `LUISA_ERROR[_WITH_LOCATION]` logs and **aborts** (fatal programming/unrecoverable errors only).
  - **Never `throw`** in project-owned C++ (checked by `python scripts/check_cpp_no_throw.py` in CI; targets build with `exceptions = "no-cxx"` and `_HAS_EXCEPTIONS=0`).
  - Report failures via invalid handles (`operator bool`), `Shader::compile_ok()`, `luisa::optional`, or status codes; log `LUISA_WARNING` and skip recoverable loop errors.
  - Rare third-party/test boundaries: enable `enable_exception = true` only on that target (e.g. `src/py/xmake.lua`), or guard with `#if defined(__cpp_exceptions)`.

### Fiber (`<luisa/core/fiber.h>`, marl-backed)

```cpp
luisa::fiber::scheduler sched(4); // RAII bind/unbind; default = all cores
luisa::fiber::event evt(luisa::fiber::event::Mode::Manual, false); // signal/clear/wait/test/is_signalled
luisa::fiber::counter cnt(3); // add/done/wait; also mutex, lock, condition_variable
luisa::fiber::schedule([]() noexcept {});
auto e = luisa::fiber::async([]() noexcept { return 42; }); e.wait();
luisa::fiber::parallel(n, [](uint32_t i) noexcept {});           // or (begin, end), iter range, internal_jobs
auto c = luisa::fiber::async_parallel(n, [](uint32_t i) noexcept {}); c.wait(); // or external counter
uint32_t nw = luisa::fiber::worker_thread_count();
uint64_t fid = luisa::fiber::get_id(); // stable across fiber thread migration; prefer over std::this_thread::get_id()
luisa_fiber_defer(cleanup());
```

### STL (`include/luisa/core/stl/`)

Backed by `std::` or EASTL (`LUISA_USE_SYSTEM_STL`), all in `luisa::`.

| Header | Key APIs |
|---|---|
| `stl/memory.h` | `allocator`, `64_k`/`16_M`/`2_G`, `unique_ptr`/`shared_ptr`/`weak_ptr`, `make_unique`/`make_shared`, `span`, `{allocate,deallocate,new,delete}_with_allocator`, `bit_cast` |
| `stl/{string,format}.h` | `string`, `u8string`, `wstring`, `string_hash`, `format`, `to_string`, `hash_to_string` |
| `stl/vector.h` | `vector`, `fixed_vector<T,N>`, `bitvector`, `enlarge_by(vec, n)` (uninit), `vector_resize`, `size_bytes` |
| `stl/{unordered_map,map,fixed_map,vector_map}.h` | Dense `unordered_map/set`, ordered `map/set/multi*`, `fixed_*<...,N>`, sorted-vector `vector_*` |
| `stl/{deque,queue,stack,priority_queue,list,ring_buffer}.h` | `deque`, `queue`, `stack`, `priority_queue`, `[fixed_][forward_]list`, `[fixed_]ring_buffer` (EASTL only) |
| `stl/lru_cache.h` | `lru_cache` (`emplace`, `at`->`optional`, `touch`), thread-safe `LRUCache::create` (`set_delete_callback`, `fetch`, `update`) |
| `stl/{optional,variant}.h` | `optional`, `make_optional`, `nullopt`, `variant`, `holds_alternative`, `get`, `get_if`, `visit` |
| `stl/functional.h` | `function`, `move_only_function`, `less`/`equal_to`/`greater`, `make_overloaded`, `lazy_construct`, `make_finally` (EASTL only) |
| `stl/{hash,iterator,algorithm,pdqsort,filesystem,sstream}.h` | `hash_value`, `hash_combine`, `hash128`, `range([b,]e[,s])`, `sort` (pdqsort), `transform`, `binary_search`, `pdqsort[_branchless]`, `filesystem::path`, `stringstream`/`istringstream`/`ostringstream` |
