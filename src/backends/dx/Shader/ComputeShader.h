#pragma once
#include <Shader/Shader.h>
#include <luisa/core/binary_io.h>
#ifdef LUISA_ENABLE_XIR
// Native XIR -> DXIL compile result. `entry.h` carries the target
// contract and the target-neutral `lc::shader_abi::Property`, and never an
// HLSL header.
#include <dxil_codegen/entry.h>
#else
namespace lc::hlsl {
struct CodegenResult;
}// namespace lc::hlsl
#endif
namespace lc::dx {
class ShaderSerializer;
class BindlessArray;
class ComputeShader final : public Shader {
    friend class ShaderSerializer;

public:
    struct CapturedAccelInstPatch {
        uint32_t prop_offset{0u};
        TopAccel const *accel{nullptr};
    };

private:
    ComPtr<ID3D12PipelineState> _pso;
    // Human-readable kernel label (ShaderOption::name or kernel_<hash>) used
    // for PIX events and the PSO's debug name.
    vstd::string _label;
    vstd::vector<luisa::compute::Argument> _arg_bindings;
    Device *_device;
    uint3 _block_size;
    bool _captured_has_uniforms{false};
    bool _captured_can_fast_preprocess{false};
    bool _captured_can_fast_bind{false};
    vstd::vector<BufferView> _captured_readonly_buffers;
    vstd::vector<BufferView> _captured_writable_buffers;
    vstd::vector<BindlessArray *> _captured_bindless;
    vstd::vector<std::pair<uint64_t, bool>> _captured_accels;
    vstd::vector<BindProperty> _captured_bind_props;
    vstd::vector<CapturedAccelInstPatch> _captured_accel_inst_patches;
    vstd::vector<uint8_t> _captured_prop_is_dynamic;
    void _init_captured_preprocess();
    ComputeShader(
        uint3 blockSize,
        Device *device,
        vstd::vector<shader_abi::Property> &&prop,
        vstd::vector<SavedArgument> &&args,
        vstd::vector<luisa::compute::Argument> &&bindings,
        vstd::vector<std::pair<vstd::string, Type const *>> &&printers,
        ComPtr<ID3D12RootSignature> &&rootSig,
        ComPtr<ID3D12PipelineState> &&pso,
        uint validation_count);

    mutable ComPtr<ID3D12CommandSignature> _cmd_sig;
    mutable std::mutex _cmd_sig_mtx;
    #ifndef LUISA_ENABLE_XIR
    static ComputeShader *_compile_compute_impl(
        luisa::BinaryIO const *file_io,
        luisa::compute::Profiler *profiler,
        Device *device,
        Function kernel,
        vstd::function<hlsl::CodegenResult()> const &codegen,
        vstd::function<uint(hlsl::CodegenResult const &)> const &choose_shader_model,
        vstd::optional<vstd::MD5> const &md5,
        vstd::vector<luisa::compute::Argument> &&bindings,
        uint3 blockSize,
        vstd::string_view fileName,
        CacheType cacheType,
        bool enableUnsafeMath,
        bool debug,
        vstd::optional<uint> explicit_validation_count);
    #endif

public:
    static constexpr uint64_t kDispatchIndirectStride = 28;
    ID3D12PipelineState *pso() const { return _pso.Get(); }
    [[nodiscard]] vstd::string_view label() const noexcept { return _label; }
    [[nodiscard]] const char *label_c_str() const noexcept { return _label.c_str(); }
    // Stores the kernel label and applies it to the PSO as its D3D12 debug name.
    void set_label(vstd::string_view label);
    vstd::span<luisa::compute::Argument const> arg_bindings() const { return _arg_bindings; }
    [[nodiscard]] bool captured_has_uniforms() const noexcept { return _captured_has_uniforms; }
    [[nodiscard]] bool captured_can_fast_preprocess() const noexcept { return _captured_can_fast_preprocess; }
    [[nodiscard]] bool captured_can_fast_bind() const noexcept { return _captured_can_fast_bind; }
    [[nodiscard]] vstd::span<BufferView const> captured_readonly_buffers() const noexcept { return _captured_readonly_buffers; }
    [[nodiscard]] vstd::span<BufferView const> captured_writable_buffers() const noexcept { return _captured_writable_buffers; }
    [[nodiscard]] vstd::span<BindlessArray *const> captured_bindless() const noexcept { return _captured_bindless; }
    [[nodiscard]] vstd::span<std::pair<uint64_t, bool> const> captured_accels() const noexcept { return _captured_accels; }
    [[nodiscard]] vstd::span<BindProperty const> captured_bind_props() const noexcept { return _captured_bind_props; }
    [[nodiscard]] vstd::span<CapturedAccelInstPatch const> captured_accel_inst_patches() const noexcept { return _captured_accel_inst_patches; }
    [[nodiscard]] vstd::span<uint8_t const> captured_prop_is_dynamic() const noexcept { return _captured_prop_is_dynamic; }
    ID3D12CommandSignature *cmd_sig() const;
    Device *get_device() const { return _device; }
    Tag get_tag() const { return Tag::ComputeShader; }
    uint3 block_size() const { return _block_size; }
    #ifdef LUISA_ENABLE_XIR
    // ---------------------------------------------------------------------
    // Native XIR -> DXIL JIT
    // ---------------------------------------------------------------------
    // `codegen` runs the native compiler (`lc::dxil::compile_dxil`) lazily, so a
    // cache hit never wastes a compile. On a miss the result supplies the DXIL
    // container, the root-signature properties, the argument usages and the
    // target requirements that are persisted in the artifact.
    static ComputeShader *compile_native_dxil(
        luisa::BinaryIO const *file_io,
        luisa::compute::Profiler *profiler,
        Device *device,
        Function kernel,
        vstd::function<lc::dxil::DxilResult()> const &codegen,
        vstd::optional<vstd::MD5> const &checkMD5,
        vstd::vector<luisa::compute::Argument> &&bindings,
        uint3 blockSize,
        vstd::string_view fileName,
        CacheType cacheType,
        bool bypass_cache_read = false,
        luisa::string_view stats_file_path = {},
        luisa::string_view label_override = {});
    // Records one native DXIL artifact + optional disassembly in the shader
    // manifest directory (profiling plan A5). No-op when the manifest is off.
    static void record_native_dxil_manifest(
        Function kernel,
        lc::dxil::DxilResult const &result,
        luisa::string_view label,
        luisa::string_view shader_name,
        uint3 block_size,
        luisa::string_view stats_file_path,
        double compile_ms) noexcept;
    // Native XIR -> DXIL AOT
    // ---------------------------------------------------------------------
    // Native XIR -> DXIL AOT
    // ---------------------------------------------------------------------
    // Writes the v8 `XIR_DXIL` artifact for an already compiled result. Returns
    // true when the artifact exists after the call (freshly written or already up
    // to date) and false when the compile failed or the write was rejected.
    // Nothing here touches DXC or a shader compiler: the file is produced purely
    // from the result, so AOT works in a process that never loads `dxcompiler`.
    static bool save_native_dxil(
        luisa::BinaryIO const *file_io,
        luisa::compute::Profiler *profiler,
        Function kernel,
        lc::dxil::DxilResult const &result,
        vstd::MD5 const &checkMD5,
        vstd::string_view fileName);
    static ComputeShader *load_preset_compute(
        luisa::BinaryIO const *file_io,
        luisa::compute::Profiler *profiler,
        Device *device,
        vstd::span<Type const *const> types,
        vstd::string_view fileName);
    #else
    static ComputeShader *compile_compute(
        luisa::BinaryIO const *file_io,
        luisa::compute::Profiler *profiler,
        Device *device,
        Function kernel,
        vstd::function<hlsl::CodegenResult()> const &codegen,
        vstd::optional<vstd::MD5> const &md5,
        vstd::vector<luisa::compute::Argument> &&bindings,
        uint3 blockSize,
        uint shaderModel,
        vstd::string_view fileName,
        CacheType cacheType,
        bool enableUnsafeMath,
        bool debug,
        uint validation_count);
    static ComputeShader *compile_compute(
        luisa::BinaryIO const *file_io,
        luisa::compute::Profiler *profiler,
        Device *device,
        Function kernel,
        vstd::function<hlsl::CodegenResult()> const &codegen,
        vstd::function<uint(hlsl::CodegenResult const &)> const &choose_shader_model,
        vstd::optional<vstd::MD5> const &md5,
        vstd::vector<luisa::compute::Argument> &&bindings,
        uint3 blockSize,
        vstd::string_view fileName,
        CacheType cacheType,
        bool enableUnsafeMath,
        bool debug);
    // Returns true if the bytecode file was written (or cache hit).
    // Returns false if DXC compilation failed — the caller can continue
    // instead of being killed by std::abort (which LUISA_ERROR does).
    static bool save_compute(
        luisa::BinaryIO const *file_io,
        luisa::compute::Profiler *profiler,
        Function kernel,
        hlsl::CodegenResult &codegen,
        uint3 blockSize,
        uint shaderModel,
        vstd::string_view fileName,
        bool enableUnsafeMath,
        bool debug);
    static ComputeShader *load_preset_compute(
        luisa::BinaryIO const *file_io,
        luisa::compute::Profiler *profiler,
        Device *device,
        vstd::span<Type const *const> types,
        vstd::string_view fileName);
    #endif
    ComputeShader(
        uint3 blockSize,
        vstd::vector<shader_abi::Property> &&properties,
        vstd::vector<SavedArgument> &&args,
        vstd::span<std::byte const> binData,
        vstd::vector<luisa::compute::Argument> &&bindings,
        vstd::vector<std::pair<vstd::string, Type const *>> &&printers,
        uint validation_count,
        Device *device);
    ~ComputeShader();
    KILL_COPY_CONSTRUCT(ComputeShader)
    KILL_MOVE_CONSTRUCT(ComputeShader)
};
}// namespace lc::dx
