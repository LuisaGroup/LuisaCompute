# Typed device queries

The runtime accepts both existing string keys and typed queries. A typed query defines a versioned `query_name` and a `decode(luisa::string_view)` function. The backend answers through the existing `DeviceInterface::query` entry point. The decoder must return an owning result because the reply is valid only during decoding. Unsupported queries return an empty string.

## Adding a query

1. Define one shared schema in a runtime header. Give it a stable key of the form `<topic>.v<major>`, an encoder and a decoder. Keep platform handles and SDK types inside the backend. Document units and whether each measurement describes the device, a heap or the current process.
2. Match the shared key in each supporting backend. Populate only fields the bound device can report, then return the schema's encoded string. Leave unrelated keys available to the existing query handler.
3. Call `device.query<Schema>()` from C++ or use the same versioned key through `DeviceInterface::query`. Treat an empty or invalid reply as unavailable. A caller that needs several fields must check each one before using the result.
4. Add optional fields within a version. Preserve earlier keys and units. Introduce a new major version if the encoding or meaning of a field changes.

The typed API adds no virtual methods and passes no C++ structs across the plugin boundary. Older plugins can continue to answer their original keys.

## Memory snapshot

~~~cpp
#include <luisa/runtime/device.h>
#include <luisa/runtime/rhi/device_memory_info.h>

auto memory = device.query<luisa::compute::DeviceMemoryInfo>();
if (memory && memory->local_budget_bytes && memory->local_usage_bytes) {
    auto budget = *memory->local_budget_bytes;
    auto usage = *memory->local_usage_bytes;
    auto headroom = budget > usage ? budget - usage : 0u;
    // Compare headroom with the planned allocation and safety reserve.
}
~~~

`memory_info.v1` returns a space-separated list of `key=value` pairs. Values are unsigned decimal integers. Every field is optional. Missing fields indicate unavailable measurements. Zero is a measured value. The decoder rejects duplicate known fields, malformed values and overflow. New numeric keys can be added in any order. Incompatible changes require a new query name.

| Field | Meaning |
| --- | --- |
| `total_bytes` | Capacity reported by the runtime or selected local heap |
| `free_bytes` | Runtime availability on HIP or usable local heap headroom on Vulkan. DX omits this field |
| `nonlocal_free_bytes` | Usable host-visible nonlocal heap headroom when available |
| `local_budget_bytes`, `local_usage_bytes` | Local process budget and current charge |
| `nonlocal_budget_bytes`, `nonlocal_usage_bytes` | Nonlocal process budget and current charge |
| `system_available_bytes` | Minimum of available physical memory, commit and virtual address space on Windows |
| `adapter_luid` | Verified Windows adapter LUID encoded as an unsigned 64-bit integer |
| `discrete_host_mapping` | 1 for a discrete adapter capable of host mapping, 0 when known to lack it. Check the memory extension before use |
| `blas_allocation_alignment_bytes` | Power-of-two placement alignment of an imported archive BLAS, when exposed |

HIP, DX and Vulkan implement this schema. On Windows the local and nonlocal process values come from DXGI for the bound adapter. Vulkan on other platforms uses the corresponding Vulkan heap reports when available. Multiple memory types sharing a heap contribute only once. For each memory class Vulkan selects the eligible heap with the largest capacity. Memory type order breaks ties. The heap stays stable as usage changes, so consecutive measurements refer to the same heap.

Measurements may change while a snapshot is being taken. When both runtime availability and process headroom are known, allow for the smaller value and a safety reserve. Recheck before large allocations. A query cannot guarantee successful allocation or residency.

## Execution properties

Use `device.query<luisa::compute::DeviceExecutionInfo>()` with
`<luisa/runtime/rhi/device_execution_info.h>`. The query `execution_info.v1`
uses the same unsigned numeric fields as the memory snapshot. Only `model`
is required. Unknown numeric fields are ignored. An absent capability defaults
to false, and a missing stride is unknown. Invalid values and duplicate known
fields invalidate the reply.

| Field | Meaning |
| --- | --- |
| `model` | 0 unknown, 1 scalar CPU, 2 vector CPU, 3 GPU. Check `compute_warp_size()` for the selected device's actual width |
| `independent_procedural_bounds` | 1 allows release of input AABBs after a synchronized final build of an immutable procedural BLAS. Keep inputs for updates, rebuilds and validation |
| `instance_update_stride` | Bytes per native instance update. Zero indicates an unknown size |
| `driver_pipeline_optimization` | 1 when a separate driver pipeline optimization option is available |
| `batch_copy_cmd` | 1 for support of batched buffer copy commands |
| `timeline_active` | 1 for an active timeline accepting `timeline_mark:`, `timeline_label:`, `timeline_submit_seq` and `timeline_flush` |

`Context::discover_backends(directory)` lists installed and statically registered
plugins without initializing drivers. `Context::backend_execution_model(name)`
returns the optional build declaration for initial device selection. This lookup
does not check hardware availability. After creation, use the typed query on the
actual device. A plugin can declare its model with the CMake `MODEL` argument
of `luisa_compute_add_backend`. Unknown plugins can still be selected explicitly.
