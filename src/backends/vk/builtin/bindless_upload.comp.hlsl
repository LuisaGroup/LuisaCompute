// LEGACY (plan 08 §5, M1b): this HLSL source is NO LONGER BUILT. Both build
// systems compile the native GLSL 450 sibling `bindless_upload.comp` with the
// glslang GLSL front end (no `-D`) and validate it with spirv-val. Kept only
// because `src/backends/tools/main.cpp` and `scripts/verify_compile_builtin.py`
// still reference the path; do not re-enable the HLSL route for built-ins.
struct Element {
    uint buffer;
    uint texture2d;
    uint texture3d;
};

struct Source {
    uint index;
    Element element;
};

RWStructuredBuffer<Element> destination : register(u1);
StructuredBuffer<Source> source : register(t0);

struct PushConstants {
    uint count;
};

[[vk::push_constant]] ConstantBuffer<PushConstants> pc;

[numthreads(256, 1, 1)]
void main(uint id : SV_DispatchThreadID) {
    if (id >= pc.count) { return; }
    Source value = source[id];
    destination[value.index] = value.element;
}
