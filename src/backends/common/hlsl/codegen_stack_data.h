#pragma once
#include <luisa/vstl/common.h>
#include <luisa/ast/function_builder.h>
#include "hlsl_codegen.h"
#include "struct_generator.h"
#include "access_chain.h"
namespace lc::hlsl {

struct CodegenStackData : public vstd::IOperatorNewBase {
    CodegenUtility *util;
    vstd::StringBuilder *incrementalFunc;
    luisa::compute::Function kernel;
    vstd::unordered_map<Type const *, uint64> structTypes;
    vstd::unordered_map<uint64, uint64> constTypes;
    vstd::unordered_map<uint64_t /* hash */, std::pair<uint64, luisa::string>> funcTypes;
    vstd::vector<StructGenerator *> customStructVector;
    vstd::HashMap<Type const *, vstd::unique_ptr<StructGenerator>> customStruct;
    vstd::vector<StructGenerator *> customStructVectorAliased;
    vstd::HashMap<Type const *, vstd::unique_ptr<StructGenerator>> customStructAliased;
    vstd::HashMap<luisa::compute::detail::FunctionBuilder const *, vstd::unordered_set<uint>> globallyCoherentBuffers;
    vstd::unordered_set<Type const *> originToAliasedTypes;
    vstd::unordered_set<Type const *> aliasedToOriginTypes;
    vstd::unordered_map<uint, uint> arguments;
    vstd::unordered_map<Type const *, vstd::string> internalStruct;
    // Member packing of generated structs (see `plan_struct_packing`), cached per
    // struct type because both the struct emitter and every member access ask
    // for it.
    vstd::HashMap<Type const *, vstd::unique_ptr<StructPacking>> structPacking;
    vstd::vector<std::pair<vstd::string, Type const *>> printer;
    enum class FuncType : uint8_t {
        Kernel,
        Vert,
        Pixel,
        Callable
    };
    enum class CondOptValue : uint32_t {
        None = 0,
        Flatten = 1,
        Branch = 2,
        ForceCase = 4
    };
    FuncType funcType;
    CondOptValue cond_opt_value = CondOptValue::None;
    bool isRaster : 1 = false;
    bool isRayTracing : 1 = false;
    bool isSpirv : 1 = false;
    bool noRegister : 1 = false;
    bool isPixelShader : 1 = false;
    bool pixelFirstArgIsStruct : 1 = false;
    bool pixelUseBarycentric : 1 = false;
    bool pixelUseFrontFacing : 1 = false;
    bool useTex2DBindless : 1 = false;
    bool useTex3DBindless : 1 = false;
    bool useBufferBindless : 1 = false;
      bool enable_debug_info : 1 = false;
      bool enable_fast_math : 1 = false;
      bool use_8bit : 1 = false;
        // `[WaveSize(N)]` is a Shader Model 6.6 attribute; the host enables this
        // only when the compile profile is SM 6.6+.
        bool wave_size_attribute_supported : 1 = true;
        // When true, `default_warp_size` is the backend-resolved effective warp
        // size and overrides the kernel's `allowed_warp_size()` hint (used by
        // backends that already downgraded an unsupported Hint to the device
        // default). Direct codegen callers keep the kernel declaration winning.
        bool prefer_default_warp_size : 1 = false;
      // Deduplicates generated HLSL wave scalarization helpers.
      vstd::unordered_set<uint64_t> wave_helper_funcs;
    // A 64-bit atomic was emitted (int64/uint64, or float64, which lowers
    // through a 64-bit integer view). DXIL only has these from Shader
    // Model 6.6 on, so the DirectX backend selects its shader model
    // from this flag.
    bool use_atomic64 : 1 = false;
    bool emulate_8bit : 1 = false;
    luisa::optional<uint8_t> default_warp_size{luisa::nullopt};
    // Software BF16 emulation: the immutable header carries
    // builtin/bfloat16_fallback.bytes (BF16 is then the raw 16-bit pattern of
    // `lc_bf16_t`/`lc_bf16_tN`) and every BF16 operation is emitted as a
    // `_lc_bf16_*` call.
    // Set by the host when the target cannot compile the native HLSL type: the
    // DirectX backend (DXIL has no BF16 type) and the Vulkan compatibility
    // HLSL-to-SPIR-V route on a device without shaderBFloat16Type.  Off by
    // default, and inert when off.
    bool bf16_fallback : 1 = false;
    // Software (fallback) ray tracing: the `accel` argument is bound to two
    // `StructuredBuffer<uint4>` views instead of a RaytracingAccelerationStructure
    // plus a `_MeshInst` buffer, and the tracing / instance intrinsics call into
    // builtin/fallback_rtx_header.bytes.  Off by default, and inert when off: no
    // other part of the generated source depends on it
    // (DeviceConfigExt::use_fallback_rtx()).
    bool fallback_rtx : 1 = false;
    // Optional shader-capability extensions of the SPIR-V target
    // (`SpirvShaderCapabilities`).  `detail::AddHeader` turns them into the header
    // macros that select their instructions, and `$debug_break` is only emitted when
    // `abort` is set.  Empty for the DXIL backend and for a device that negotiated
    // neither extension.
    SpirvShaderCapabilities spirv_capabilities{};
    // Key: pair of (function hash, variable uid) → validate index in _validate_N array
    struct ValidateKey {
        uint64_t func_hash;
        uint32_t uid;
        bool operator==(ValidateKey const &o) const noexcept { return func_hash == o.func_hash && uid == o.uid; }
    };
    struct ValidateKeyHash {
        uint64_t operator()(ValidateKey const &k) const noexcept {
            return luisa::hash<uint64_t>{}(k.func_hash, k.uid);
        }
    };
    luisa::unordered_map<ValidateKey, uint32_t, ValidateKeyHash> validate_index_map;
    // Formal buffer/bindless-array parameters of custom callables that are
    // bound to a single unique kernel resource across all call sites.
    // Promoting them directly to the global kernel variable removes opaque
    // resource template parameters from callables (enabling SPIR-V outlining
    // and reducing HLSL/DXC template bloat).
    luisa::unordered_map<ValidateKey, Variable, ValidateKeyHash> promoted_resource_args;
    [[nodiscard]] Variable const *FindPromotedResourceArg(
        Function func, Variable const &v) const noexcept {
        if (promoted_resource_args.empty() || !func ||
            func.tag() == Function::Tag::KERNEL ||
            (v.tag() != Variable::Tag::BUFFER &&
             v.tag() != Variable::Tag::BINDLESS_ARRAY)) {
            return nullptr;
        }
        auto it = promoted_resource_args.find(ValidateKey{func.hash(), v.uid()});
        return it != promoted_resource_args.end() ? &it->second : nullptr;
    }
    [[nodiscard]] bool IsPromotedResourceArg(
        Function func, Variable const &v) const noexcept {
        return FindPromotedResourceArg(func, v) != nullptr;
    }
    uint64 count = 0;
    uint64 constCount = 0;
    uint64 funcCount = 0;
    uint64 tempCount = 0;
    uint64 structCount = 0;
    uint64 argOffset = 0;
    int64_t appdataId = -1;
    int64 scopeCount = -1;

    vstd::function<void(Type const *)> generateStruct;
    vstd::function<void(Type const *)> generateAliasedStruct;
    SharedVarSet sharedVariable;
    vstd::unordered_set<AccessChain, AccessHash> atomicsFuncs;
    Expression const *tempSwitchExpr;
    size_t tempSwitchCounter = 0;
    CodegenStackData();
    AccessChain const &GetAtomicFunc(
        Function func,
        CallOp op,
        Variable const &rootVar,
        Type const *retType,
        luisa::span<Expression const *const> exprs);
    void Clear();
    /// Member packing of `t`, computed once per struct type.
    StructPacking const &GetStructPacking(Type const *t);
    vstd::string_view CreateStruct(Type const *t);
    std::pair<vstd::string_view, bool> CreateAliasedStruct(Type const *t);
    std::pair<uint64, bool> GetConstCount(uint64 data);
    std::pair<uint64, luisa::string> const &GetFuncCountAndName(Function f);
    uint64 GetTypeCount(Type const *t);
    ~CodegenStackData();
    static vstd::unique_ptr<CodegenStackData> Allocate(CodegenUtility *util);
    static void DeAllocate(vstd::unique_ptr<CodegenStackData> &&v);
};
}// namespace lc::hlsl
