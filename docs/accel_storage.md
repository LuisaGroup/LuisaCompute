# Acceleration structure storage

`AccelOption::storage` defaults to `DEFAULT`. Existing acceleration structures
keep their normal build, update and shader instance-buffer behavior.

For large, immutable triangle instance sets, a discrete GPU can traverse a
top-level acceleration structure (TLAS) in GPU-accessible host memory. Meshes
remain separate resources. A placement request never changes mesh residency.
Use the normal instance API and build command.

```cpp
using namespace luisa::compute;
auto sizes = Accel::query_static_sizes(device, 1u);
if (sizes.host_bytes != 0u) {
    auto accel = device.create_accel({.storage = AccelOption::Storage::HOST});
    accel.emplace_back(mesh);
    stream << accel.build() << synchronize();
    auto info = accel.storage_info();
    if (info.host_bytes || info.local_bytes) {
        // Use accel for traversal while mesh and its BLAS address stay valid.
    }
}
```

## Choosing a policy

* `HOST` requests nonlocal TLAS storage. Backends can still require a small
  local binding and local temporary storage during construction.
* `PREFER_DEVICE` allows the same immutable build with a device-local result
  when supported. The result may still be in host memory. Budget for both
  possibilities. DX, HIP and Vulkan support device-local results. Check
  the reported byte counts after the build to confirm placement.
* Use `DEFAULT` for ordinary scenes, mixed geometry, motion, updates,
  compaction and instance data access from shaders.

The size query returns zeroes when explicit placement is unavailable. Check
the host and local estimates against current [device budgets](device_queries.md).
Scratch and input sizes cover the native build. The temporary local size is
already part of those two amounts. Account separately for CPU command storage,
driver pools and other work in flight. Dynamic size estimates from
`Accel::query_dynamic_sizes` are optional. Zero indicates an unknown cost.

## Build and lifetime

Use a fresh TLAS on a compute or graphics stream on the same device. Explicit
placement supports a single complete build of fixed triangle meshes with
8-bit masks and 24-bit user IDs. Instance indices follow insertion order.
Keep the meshes alive and their bottom-level addresses fixed until all
traversals are complete. Use external buffers for per-instance shader data.

The explicit build waits for earlier stream commands, including any pending
BLAS builds. Submit it before any commands that depend on the result. Check
`storage_info()` after synchronization. The reported byte counts describe
persistent allocations. Two zeroes mean the build was unavailable or failed.
In that case discard the TLAS and use a fresh default TLAS or page the
instance set. The validation layer currently disables explicit placement
because native builds do not register BLAS references with that layer.
