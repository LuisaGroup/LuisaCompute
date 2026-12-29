// ---------------------------------------------------------------------------
// luisa::dxil::Builder — public low-level DXIL builder facade.
//
// This translation unit is the *only* place where the builder talks to the
// vendored DXC / LLVM 3.7 implementation.  It reproduces, opcode by opcode,
// the state that `DxilGenerationPass::runOnModule()` leaves behind so that the
// low-level DXIL passes (see plans/03) can run on the module afterwards:
//
//   * hlsl::DxilModule created with GetOrCreateDxilModule(/*skipInit=*/true),
//   * ShaderModel / ValidatorVersion / UseMinPrecision / data layout,
//   * EntryFunction + EntryFunctionName (non-library) or a fully populated
//     DxilEntryPropsMap (library),
//   * DxilCBuffer / DxilResource / DxilSampler registrations whose global
//     symbols are added to DxilModule::GetLLVMUsed(),
//   * dx.op.createHandleForLib handles (lowered by
//     DxilLowerCreateHandleForLib into CreateHandle for SM 6.0-6.5, or
//     CreateHandleFromBinding + AnnotateHandle for SM 6.6+),
//   * I/O signatures built through DxilSignature/DxilSignatureElement and
//     packed with hlsl::PackDxilSignature(),
//   * plain LLVM 3.7 SSA IR through llvm::IRBuilder<>.
//
// Every public entry point is `noexcept`: anything that the vendored DXC code
// may raise (hlsl::Exception / std::exception / ...) is caught at this
// boundary and converted into a Diagnostics entry, so that Builder::build()
// reports the failure instead of terminating the process.
// ---------------------------------------------------------------------------

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <luisa/core/basic_types.h>
#include <luisa/core/clock.h>
#include <luisa/core/concepts.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/format.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/optional.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>

#include <dxil_builder/dxil_builder.h>
#include <dxil_builder/dxil_config.h>
#include <dxil_builder/dxil_opcodes.h>
#include <dxil_builder/dxil_options.h>
#include <dxil_builder/dxil_resources.h>
#include <dxil_builder/dxil_types.h>

#include <dxc/DXIL/DxilCBuffer.h>
#include <dxc/DXIL/DxilCompType.h>
#include <dxc/DXIL/DxilConstants.h>
#include <dxc/DXIL/DxilEntryProps.h>
#include <dxc/DXIL/DxilFunctionProps.h>
#include <dxc/DXIL/DxilInterpolationMode.h>
#include <dxc/DXIL/DxilMetadataHelper.h>
#include <dxc/DXIL/DxilModule.h>
#include <dxc/DXIL/DxilOperations.h>
#include <dxc/DXIL/DxilResource.h>
#include <dxc/DXIL/DxilResourceBinding.h>
#include <dxc/DXIL/DxilResourceProperties.h>
#include <dxc/DXIL/DxilSampler.h>
#include <dxc/DXIL/DxilSemantic.h>
#include <dxc/DXIL/DxilShaderModel.h>
#include <dxc/DXIL/DxilSignature.h>
#include <dxc/DXIL/DxilSignatureElement.h>
#include <dxc/DXIL/DxilSubobject.h>
#include <dxc/DXIL/DxilTypeSystem.h>
#include <dxc/DXIL/DxilUtil.h>
#include <dxc/DxilRootSignature/DxilRootSignature.h>
#include <dxc/HLSL/DxilPackSignatureElement.h>
#include <dxc/Support/WinIncludes.h>// HRESULT / Windows types for hlsl::Exception
#include <dxc/Support/exception.h>
#include <dxc/dxcapi.h>// IDxcBlob / IDxcBlobEncoding for the root-signature serializer

#include <llvm/ADT/APFloat.h>
#include <llvm/ADT/APInt.h>
#include <llvm/ADT/ArrayRef.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/StringRef.h>
#include <llvm/ADT/Twine.h>
#include <llvm/IR/Attributes.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/GlobalVariable.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>
#include <llvm/Support/FileSystem.h>// GetFileSystemTlsStatus / SetupPerThreadFileSystem
#include <llvm/Support/raw_ostream.h>
#if defined(_WIN32)
#include <llvm/Support/MSFileSystem.h>// CreateMSFileSystemForDisk
#endif

#include "dxil_internal.h"

namespace luisa::dxil {

namespace {

// The vendored DXC tree keeps LLVM's file-system access behind a *per-thread*
// MSFileSystem (vendor/lib/Support/Windows/MSFileSystem.inc.cpp) that asserts
// with "otherwise, TLS not initialized" when a legacy code path queries it
// before the calling thread has been set up. DxcInitThreadMalloc() in the full
// DXC performs that setup next to the task allocator; the pruned subset vendors
// only the allocator half, so the facade installs the file system itself.
// Without it, disassembling a foreign or corrupt buffer trips a DXASSERT
// (-> __debugbreak) in a debug build instead of reporting a diagnostic, which
// would break the fail-closed contract of the public API.
#if defined(_WIN32)
// The TLS slot is process wide: set it up exactly once and never release it,
// because CleanupPerThreadFileSystem() would pull the slot out from under other
// threads that are still using it.
[[nodiscard]] bool ensure_file_system_tls() noexcept {
    static const bool ready = []() noexcept {
        if (!llvm::sys::fs::GetFileSystemTlsStatus()) { return true; }// already installed
        return !llvm::sys::fs::SetupPerThreadFileSystem();
    }();
    return ready;
}

// Owns the MSFileSystem of the calling thread and unhooks it before the object
// dies at thread exit; the TLS slot itself outlives every thread.
struct ThreadFileSystem {
    std::unique_ptr<llvm::sys::fs::MSFileSystem> file_system;
    ~ThreadFileSystem() noexcept {
        if (file_system != nullptr) {
            (void)llvm::sys::fs::SetCurrentThreadFileSystem(nullptr);
        }
    }
};

void ensure_thread_file_system() noexcept {
    if (!ensure_file_system_tls()) { return; }
    thread_local ThreadFileSystem holder;
    if (holder.file_system != nullptr) { return; }
    if (llvm::sys::fs::GetCurrentThreadFileSystem() != nullptr) { return; }// installed elsewhere
    llvm::sys::fs::MSFileSystem *file_system = nullptr;
    if (::CreateMSFileSystemForDisk(&file_system) != S_OK || file_system == nullptr) { return; }
    if (llvm::sys::fs::SetCurrentThreadFileSystem(file_system)) {
        delete file_system;// somebody raced us to it; ours is redundant
        return;
    }
    holder.file_system.reset(file_system);
}
#else
void ensure_thread_file_system() noexcept {}// the MSFileSystem TLS is Windows only
#endif

}// namespace

// ===========================================================================
// Compile-time verification of the public <-> DXC enum correspondence
// ===========================================================================
//
// The public headers document that their enumerators are numerically identical
// to the hlsl::DXIL ones; these assertions turn that documentation into a build
// failure if the vendored DXC is ever resynchronized with different values.

static_assert(static_cast<uint32_t>(ShaderKind::Pixel) ==
                  static_cast<uint32_t>(hlsl::DXIL::ShaderKind::Pixel) &&
              static_cast<uint32_t>(ShaderKind::Vertex) ==
                  static_cast<uint32_t>(hlsl::DXIL::ShaderKind::Vertex) &&
              static_cast<uint32_t>(ShaderKind::Geometry) ==
                  static_cast<uint32_t>(hlsl::DXIL::ShaderKind::Geometry) &&
              static_cast<uint32_t>(ShaderKind::Hull) ==
                  static_cast<uint32_t>(hlsl::DXIL::ShaderKind::Hull) &&
              static_cast<uint32_t>(ShaderKind::Domain) ==
                  static_cast<uint32_t>(hlsl::DXIL::ShaderKind::Domain) &&
              static_cast<uint32_t>(ShaderKind::Compute) ==
                  static_cast<uint32_t>(hlsl::DXIL::ShaderKind::Compute) &&
              static_cast<uint32_t>(ShaderKind::Library) ==
                  static_cast<uint32_t>(hlsl::DXIL::ShaderKind::Library) &&
              static_cast<uint32_t>(ShaderKind::Mesh) ==
                  static_cast<uint32_t>(hlsl::DXIL::ShaderKind::Mesh) &&
              static_cast<uint32_t>(ShaderKind::Amplification) ==
                  static_cast<uint32_t>(hlsl::DXIL::ShaderKind::Amplification) &&
              static_cast<uint32_t>(ShaderKind::Node) ==
                  static_cast<uint32_t>(hlsl::DXIL::ShaderKind::Node),
              "luisa::dxil::ShaderKind must mirror hlsl::DXIL::ShaderKind.");

static_assert(static_cast<uint32_t>(RayTracingShaderKind::RayGeneration) ==
                      static_cast<uint32_t>(hlsl::DXIL::ShaderKind::RayGeneration) &&
                  static_cast<uint32_t>(RayTracingShaderKind::Intersection) ==
                      static_cast<uint32_t>(hlsl::DXIL::ShaderKind::Intersection) &&
                  static_cast<uint32_t>(RayTracingShaderKind::AnyHit) ==
                      static_cast<uint32_t>(hlsl::DXIL::ShaderKind::AnyHit) &&
                  static_cast<uint32_t>(RayTracingShaderKind::ClosestHit) ==
                      static_cast<uint32_t>(hlsl::DXIL::ShaderKind::ClosestHit) &&
                  static_cast<uint32_t>(RayTracingShaderKind::Miss) ==
                      static_cast<uint32_t>(hlsl::DXIL::ShaderKind::Miss) &&
                  static_cast<uint32_t>(RayTracingShaderKind::Callable) ==
                      static_cast<uint32_t>(hlsl::DXIL::ShaderKind::Callable),
              "luisa::dxil::RayTracingShaderKind must mirror hlsl::DXIL::ShaderKind.");

static_assert(static_cast<uint32_t>(CompType::Invalid) ==
                      static_cast<uint32_t>(hlsl::DXIL::ComponentType::Invalid) &&
                  static_cast<uint32_t>(CompType::I1) ==
                      static_cast<uint32_t>(hlsl::DXIL::ComponentType::I1) &&
                  static_cast<uint32_t>(CompType::I16) ==
                      static_cast<uint32_t>(hlsl::DXIL::ComponentType::I16) &&
                  static_cast<uint32_t>(CompType::U16) ==
                      static_cast<uint32_t>(hlsl::DXIL::ComponentType::U16) &&
                  static_cast<uint32_t>(CompType::I32) ==
                      static_cast<uint32_t>(hlsl::DXIL::ComponentType::I32) &&
                  static_cast<uint32_t>(CompType::U32) ==
                      static_cast<uint32_t>(hlsl::DXIL::ComponentType::U32) &&
                  static_cast<uint32_t>(CompType::I64) ==
                      static_cast<uint32_t>(hlsl::DXIL::ComponentType::I64) &&
                  static_cast<uint32_t>(CompType::U64) ==
                      static_cast<uint32_t>(hlsl::DXIL::ComponentType::U64) &&
                  static_cast<uint32_t>(CompType::F16) ==
                      static_cast<uint32_t>(hlsl::DXIL::ComponentType::F16) &&
                  static_cast<uint32_t>(CompType::F32) ==
                      static_cast<uint32_t>(hlsl::DXIL::ComponentType::F32) &&
                  static_cast<uint32_t>(CompType::F64) ==
                      static_cast<uint32_t>(hlsl::DXIL::ComponentType::F64) &&
                  static_cast<uint32_t>(CompType::SNormF16) ==
                      static_cast<uint32_t>(hlsl::DXIL::ComponentType::SNormF16) &&
                  static_cast<uint32_t>(CompType::UNormF16) ==
                      static_cast<uint32_t>(hlsl::DXIL::ComponentType::UNormF16) &&
                  static_cast<uint32_t>(CompType::SNormF32) ==
                      static_cast<uint32_t>(hlsl::DXIL::ComponentType::SNormF32) &&
                  static_cast<uint32_t>(CompType::UNormF32) ==
                      static_cast<uint32_t>(hlsl::DXIL::ComponentType::UNormF32) &&
                  static_cast<uint32_t>(CompType::SNormF64) ==
                      static_cast<uint32_t>(hlsl::DXIL::ComponentType::SNormF64) &&
                  static_cast<uint32_t>(CompType::UNormF64) ==
                      static_cast<uint32_t>(hlsl::DXIL::ComponentType::UNormF64) &&
                  static_cast<uint32_t>(CompType::PackedS8x32) ==
                      static_cast<uint32_t>(hlsl::DXIL::ComponentType::PackedS8x32) &&
                  static_cast<uint32_t>(CompType::PackedU8x32) ==
                      static_cast<uint32_t>(hlsl::DXIL::ComponentType::PackedU8x32) &&
                  static_cast<uint32_t>(CompType::I8) ==
                      static_cast<uint32_t>(hlsl::DXIL::ComponentType::I8) &&
                  static_cast<uint32_t>(CompType::U8) ==
                      static_cast<uint32_t>(hlsl::DXIL::ComponentType::U8) &&
                  static_cast<uint32_t>(CompType::F8_E4M3FN) ==
                      static_cast<uint32_t>(hlsl::DXIL::ComponentType::F8_E4M3FN) &&
                  static_cast<uint32_t>(CompType::F8_E5M2) ==
                      static_cast<uint32_t>(hlsl::DXIL::ComponentType::F8_E5M2),
              "luisa::dxil::CompType must mirror hlsl::DXIL::ComponentType.");

static_assert(static_cast<uint32_t>(ResourceClass::SRV) ==
                      static_cast<uint32_t>(hlsl::DXIL::ResourceClass::SRV) &&
                  static_cast<uint32_t>(ResourceClass::UAV) ==
                      static_cast<uint32_t>(hlsl::DXIL::ResourceClass::UAV) &&
                  static_cast<uint32_t>(ResourceClass::CBuffer) ==
                      static_cast<uint32_t>(hlsl::DXIL::ResourceClass::CBuffer) &&
                  static_cast<uint32_t>(ResourceClass::Sampler) ==
                      static_cast<uint32_t>(hlsl::DXIL::ResourceClass::Sampler) &&
                  static_cast<uint32_t>(ResourceClass::Invalid) ==
                      static_cast<uint32_t>(hlsl::DXIL::ResourceClass::Invalid),
              "luisa::dxil::ResourceClass must mirror hlsl::DXIL::ResourceClass.");

static_assert(static_cast<uint32_t>(ResourceKind::Texture1D) ==
                      static_cast<uint32_t>(hlsl::DXIL::ResourceKind::Texture1D) &&
                  static_cast<uint32_t>(ResourceKind::Texture2D) ==
                      static_cast<uint32_t>(hlsl::DXIL::ResourceKind::Texture2D) &&
                  static_cast<uint32_t>(ResourceKind::Texture2DMS) ==
                      static_cast<uint32_t>(hlsl::DXIL::ResourceKind::Texture2DMS) &&
                  static_cast<uint32_t>(ResourceKind::Texture3D) ==
                      static_cast<uint32_t>(hlsl::DXIL::ResourceKind::Texture3D) &&
                  static_cast<uint32_t>(ResourceKind::TextureCube) ==
                      static_cast<uint32_t>(hlsl::DXIL::ResourceKind::TextureCube) &&
                  static_cast<uint32_t>(ResourceKind::Texture1DArray) ==
                      static_cast<uint32_t>(hlsl::DXIL::ResourceKind::Texture1DArray) &&
                  static_cast<uint32_t>(ResourceKind::Texture2DArray) ==
                      static_cast<uint32_t>(hlsl::DXIL::ResourceKind::Texture2DArray) &&
                  static_cast<uint32_t>(ResourceKind::Texture2DMSArray) ==
                      static_cast<uint32_t>(hlsl::DXIL::ResourceKind::Texture2DMSArray) &&
                  static_cast<uint32_t>(ResourceKind::TextureCubeArray) ==
                      static_cast<uint32_t>(hlsl::DXIL::ResourceKind::TextureCubeArray) &&
                  static_cast<uint32_t>(ResourceKind::TypedBuffer) ==
                      static_cast<uint32_t>(hlsl::DXIL::ResourceKind::TypedBuffer) &&
                  static_cast<uint32_t>(ResourceKind::RawBuffer) ==
                      static_cast<uint32_t>(hlsl::DXIL::ResourceKind::RawBuffer) &&
                  static_cast<uint32_t>(ResourceKind::StructuredBuffer) ==
                      static_cast<uint32_t>(hlsl::DXIL::ResourceKind::StructuredBuffer) &&
                  static_cast<uint32_t>(ResourceKind::CBuffer) ==
                      static_cast<uint32_t>(hlsl::DXIL::ResourceKind::CBuffer) &&
                  static_cast<uint32_t>(ResourceKind::Sampler) ==
                      static_cast<uint32_t>(hlsl::DXIL::ResourceKind::Sampler) &&
                  static_cast<uint32_t>(ResourceKind::TBuffer) ==
                      static_cast<uint32_t>(hlsl::DXIL::ResourceKind::TBuffer) &&
                  static_cast<uint32_t>(ResourceKind::RTAccelerationStructure) ==
                      static_cast<uint32_t>(hlsl::DXIL::ResourceKind::RTAccelerationStructure) &&
                  static_cast<uint32_t>(ResourceKind::FeedbackTexture2D) ==
                      static_cast<uint32_t>(hlsl::DXIL::ResourceKind::FeedbackTexture2D) &&
                  static_cast<uint32_t>(ResourceKind::FeedbackTexture2DArray) ==
                      static_cast<uint32_t>(hlsl::DXIL::ResourceKind::FeedbackTexture2DArray) &&
                  static_cast<uint32_t>(ResourceKind::NumEntries) ==
                      static_cast<uint32_t>(hlsl::DXIL::ResourceKind::NumEntries),
              "luisa::dxil::ResourceKind must mirror hlsl::DXIL::ResourceKind.");

static_assert(static_cast<uint32_t>(SamplerKind::Default) ==
                      static_cast<uint32_t>(hlsl::DXIL::SamplerKind::Default) &&
                  static_cast<uint32_t>(SamplerKind::Comparison) ==
                      static_cast<uint32_t>(hlsl::DXIL::SamplerKind::Comparison) &&
                  static_cast<uint32_t>(SamplerKind::Mono) ==
                      static_cast<uint32_t>(hlsl::DXIL::SamplerKind::Mono) &&
                  static_cast<uint32_t>(SamplerKind::Invalid) ==
                      static_cast<uint32_t>(hlsl::DXIL::SamplerKind::Invalid),
              "luisa::dxil::SamplerKind must mirror hlsl::DXIL::SamplerKind.");

static_assert(static_cast<uint32_t>(SemanticKind::Arbitrary) ==
                      static_cast<uint32_t>(hlsl::DXIL::SemanticKind::Arbitrary) &&
                  static_cast<uint32_t>(SemanticKind::VertexID) ==
                      static_cast<uint32_t>(hlsl::DXIL::SemanticKind::VertexID) &&
                  static_cast<uint32_t>(SemanticKind::Position) ==
                      static_cast<uint32_t>(hlsl::DXIL::SemanticKind::Position) &&
                  static_cast<uint32_t>(SemanticKind::Target) ==
                      static_cast<uint32_t>(hlsl::DXIL::SemanticKind::Target) &&
                  static_cast<uint32_t>(SemanticKind::Depth) ==
                      static_cast<uint32_t>(hlsl::DXIL::SemanticKind::Depth) &&
                  static_cast<uint32_t>(SemanticKind::DispatchThreadID) ==
                      static_cast<uint32_t>(hlsl::DXIL::SemanticKind::DispatchThreadID) &&
                  static_cast<uint32_t>(SemanticKind::GroupID) ==
                      static_cast<uint32_t>(hlsl::DXIL::SemanticKind::GroupID) &&
                  static_cast<uint32_t>(SemanticKind::GroupThreadID) ==
                      static_cast<uint32_t>(hlsl::DXIL::SemanticKind::GroupThreadID) &&
                  static_cast<uint32_t>(SemanticKind::TessFactor) ==
                      static_cast<uint32_t>(hlsl::DXIL::SemanticKind::TessFactor) &&
                  static_cast<uint32_t>(SemanticKind::InsideTessFactor) ==
                      static_cast<uint32_t>(hlsl::DXIL::SemanticKind::InsideTessFactor) &&
                  static_cast<uint32_t>(SemanticKind::ViewID) ==
                      static_cast<uint32_t>(hlsl::DXIL::SemanticKind::ViewID) &&
                  static_cast<uint32_t>(SemanticKind::Barycentrics) ==
                      static_cast<uint32_t>(hlsl::DXIL::SemanticKind::Barycentrics) &&
                  static_cast<uint32_t>(SemanticKind::ShadingRate) ==
                      static_cast<uint32_t>(hlsl::DXIL::SemanticKind::ShadingRate) &&
                  static_cast<uint32_t>(SemanticKind::CullPrimitive) ==
                      static_cast<uint32_t>(hlsl::DXIL::SemanticKind::CullPrimitive) &&
                  static_cast<uint32_t>(SemanticKind::Invalid) ==
                      static_cast<uint32_t>(hlsl::DXIL::SemanticKind::Invalid),
              "luisa::dxil::SemanticKind must mirror hlsl::DXIL::SemanticKind.");

static_assert(static_cast<uint32_t>(InterpolationMode::Undefined) ==
                      static_cast<uint32_t>(hlsl::DXIL::InterpolationMode::Undefined) &&
                  static_cast<uint32_t>(InterpolationMode::Constant) ==
                      static_cast<uint32_t>(hlsl::DXIL::InterpolationMode::Constant) &&
                  static_cast<uint32_t>(InterpolationMode::Linear) ==
                      static_cast<uint32_t>(hlsl::DXIL::InterpolationMode::Linear) &&
                  static_cast<uint32_t>(InterpolationMode::LinearCentroid) ==
                      static_cast<uint32_t>(hlsl::DXIL::InterpolationMode::LinearCentroid) &&
                  static_cast<uint32_t>(InterpolationMode::LinearNoperspective) ==
                      static_cast<uint32_t>(hlsl::DXIL::InterpolationMode::LinearNoperspective) &&
                  static_cast<uint32_t>(InterpolationMode::LinearNoperspectiveCentroid) ==
                      static_cast<uint32_t>(hlsl::DXIL::InterpolationMode::LinearNoperspectiveCentroid) &&
                  static_cast<uint32_t>(InterpolationMode::LinearSample) ==
                      static_cast<uint32_t>(hlsl::DXIL::InterpolationMode::LinearSample) &&
                  static_cast<uint32_t>(InterpolationMode::LinearNoperspectiveSample) ==
                      static_cast<uint32_t>(hlsl::DXIL::InterpolationMode::LinearNoperspectiveSample) &&
                  static_cast<uint32_t>(InterpolationMode::Invalid) ==
                      static_cast<uint32_t>(hlsl::DXIL::InterpolationMode::Invalid),
              "luisa::dxil::InterpolationMode must mirror hlsl::DXIL::InterpolationMode.");

static_assert(static_cast<uint32_t>(DenormMode::Any) ==
                      static_cast<uint32_t>(hlsl::DXIL::Float32DenormMode::Any) &&
                  static_cast<uint32_t>(DenormMode::Preserve) ==
                      static_cast<uint32_t>(hlsl::DXIL::Float32DenormMode::Preserve) &&
                  static_cast<uint32_t>(DenormMode::FTZ) ==
                      static_cast<uint32_t>(hlsl::DXIL::Float32DenormMode::FTZ),
              "luisa::dxil::DenormMode must mirror hlsl::DXIL::Float32DenormMode.");

static_assert(static_cast<uint32_t>(AtomicOp::Add) ==
                      static_cast<uint32_t>(hlsl::DXIL::AtomicBinOpCode::Add) &&
                  static_cast<uint32_t>(AtomicOp::And) ==
                      static_cast<uint32_t>(hlsl::DXIL::AtomicBinOpCode::And) &&
                  static_cast<uint32_t>(AtomicOp::Or) ==
                      static_cast<uint32_t>(hlsl::DXIL::AtomicBinOpCode::Or) &&
                  static_cast<uint32_t>(AtomicOp::Xor) ==
                      static_cast<uint32_t>(hlsl::DXIL::AtomicBinOpCode::Xor) &&
                  static_cast<uint32_t>(AtomicOp::IMin) ==
                      static_cast<uint32_t>(hlsl::DXIL::AtomicBinOpCode::IMin) &&
                  static_cast<uint32_t>(AtomicOp::IMax) ==
                      static_cast<uint32_t>(hlsl::DXIL::AtomicBinOpCode::IMax) &&
                  static_cast<uint32_t>(AtomicOp::UMin) ==
                      static_cast<uint32_t>(hlsl::DXIL::AtomicBinOpCode::UMin) &&
                  static_cast<uint32_t>(AtomicOp::UMax) ==
                      static_cast<uint32_t>(hlsl::DXIL::AtomicBinOpCode::UMax) &&
                  static_cast<uint32_t>(AtomicOp::Exchange) ==
                      static_cast<uint32_t>(hlsl::DXIL::AtomicBinOpCode::Exchange),
              "luisa::dxil::AtomicOp must mirror hlsl::DXIL::AtomicBinOpCode.");

static_assert(static_cast<uint32_t>(BarrierMode::SyncThreadGroup) ==
                      static_cast<uint32_t>(hlsl::DXIL::BarrierMode::SyncThreadGroup) &&
                  static_cast<uint32_t>(BarrierMode::UAVFenceGlobal) ==
                      static_cast<uint32_t>(hlsl::DXIL::BarrierMode::UAVFenceGlobal) &&
                  static_cast<uint32_t>(BarrierMode::UAVFenceThreadGroup) ==
                      static_cast<uint32_t>(hlsl::DXIL::BarrierMode::UAVFenceThreadGroup) &&
                  static_cast<uint32_t>(BarrierMode::TGSMFence) ==
                      static_cast<uint32_t>(hlsl::DXIL::BarrierMode::TGSMFence),
              "luisa::dxil::BarrierMode must mirror hlsl::DXIL::BarrierMode.");

static_assert(static_cast<uint32_t>(SubobjectKind::StateObjectConfig) ==
                      static_cast<uint32_t>(hlsl::DXIL::SubobjectKind::StateObjectConfig) &&
                  static_cast<uint32_t>(SubobjectKind::GlobalRootSignature) ==
                      static_cast<uint32_t>(hlsl::DXIL::SubobjectKind::GlobalRootSignature) &&
                  static_cast<uint32_t>(SubobjectKind::LocalRootSignature) ==
                      static_cast<uint32_t>(hlsl::DXIL::SubobjectKind::LocalRootSignature) &&
                  static_cast<uint32_t>(SubobjectKind::SubobjectToExportsAssociation) ==
                      static_cast<uint32_t>(hlsl::DXIL::SubobjectKind::SubobjectToExportsAssociation) &&
                  static_cast<uint32_t>(SubobjectKind::RaytracingShaderConfig) ==
                      static_cast<uint32_t>(hlsl::DXIL::SubobjectKind::RaytracingShaderConfig) &&
                  static_cast<uint32_t>(SubobjectKind::RaytracingPipelineConfig) ==
                      static_cast<uint32_t>(hlsl::DXIL::SubobjectKind::RaytracingPipelineConfig) &&
                  static_cast<uint32_t>(SubobjectKind::HitGroup) ==
                      static_cast<uint32_t>(hlsl::DXIL::SubobjectKind::HitGroup) &&
                  static_cast<uint32_t>(SubobjectKind::RaytracingPipelineConfig1) ==
                      static_cast<uint32_t>(hlsl::DXIL::SubobjectKind::RaytracingPipelineConfig1),
              "luisa::dxil::SubobjectKind must mirror hlsl::DXIL::SubobjectKind.");

static_assert(static_cast<uint32_t>(StateObjectFlags::AllowLocalDependenciesOnExternalDefinitions) ==
                      static_cast<uint32_t>(hlsl::DXIL::StateObjectFlags::AllowLocalDependenciesOnExternalDefinitions) &&
                  static_cast<uint32_t>(StateObjectFlags::AllowExternalDependenciesOnLocalDefinitions) ==
                      static_cast<uint32_t>(hlsl::DXIL::StateObjectFlags::AllowExternalDependenciesOnLocalDefinitions) &&
                  static_cast<uint32_t>(StateObjectFlags::AllowStateObjectAdditions) ==
                      static_cast<uint32_t>(hlsl::DXIL::StateObjectFlags::AllowStateObjectAdditions),
              "luisa::dxil::StateObjectFlags must mirror hlsl::DXIL::StateObjectFlags.");

static_assert(static_cast<uint32_t>(RaytracingPipelineFlags::SkipTriangles) ==
                      static_cast<uint32_t>(hlsl::DXIL::RaytracingPipelineFlags::SkipTriangles) &&
                  static_cast<uint32_t>(RaytracingPipelineFlags::SkipProceduralPrimitives) ==
                      static_cast<uint32_t>(hlsl::DXIL::RaytracingPipelineFlags::SkipProceduralPrimitives) &&
                  static_cast<uint32_t>(RaytracingPipelineFlags::AllowOpacityMicromaps) ==
                      static_cast<uint32_t>(hlsl::DXIL::RaytracingPipelineFlags::AllowOpacityMicromaps),
              "luisa::dxil::RaytracingPipelineFlags must mirror hlsl::DXIL::RaytracingPipelineFlags.");

static_assert(static_cast<uint32_t>(HitGroupType::Triangle) ==
                      static_cast<uint32_t>(hlsl::DXIL::HitGroupType::Triangle) &&
                  static_cast<uint32_t>(HitGroupType::ProceduralPrimitive) ==
                      static_cast<uint32_t>(hlsl::DXIL::HitGroupType::ProceduralPrimitive),
              "luisa::dxil::HitGroupType must mirror hlsl::DXIL::HitGroupType.");

static_assert(static_cast<uint32_t>(InputPrimitive::Point) ==
                      static_cast<uint32_t>(hlsl::DXIL::InputPrimitive::Point) &&
                  static_cast<uint32_t>(InputPrimitive::Line) ==
                      static_cast<uint32_t>(hlsl::DXIL::InputPrimitive::Line) &&
                  static_cast<uint32_t>(InputPrimitive::Triangle) ==
                      static_cast<uint32_t>(hlsl::DXIL::InputPrimitive::Triangle) &&
                  static_cast<uint32_t>(InputPrimitive::LineWithAdjacency) ==
                      static_cast<uint32_t>(hlsl::DXIL::InputPrimitive::LineWithAdjacency) &&
                  static_cast<uint32_t>(InputPrimitive::TriangleWithAdjacency) ==
                      static_cast<uint32_t>(hlsl::DXIL::InputPrimitive::TriangleWithAdjacency) &&
                  static_cast<uint32_t>(InputPrimitive::ControlPointPatch1) ==
                      static_cast<uint32_t>(hlsl::DXIL::InputPrimitive::ControlPointPatch1) &&
                  static_cast<uint32_t>(InputPrimitive::ControlPointPatch32) ==
                      static_cast<uint32_t>(hlsl::DXIL::InputPrimitive::ControlPointPatch32),
              "luisa::dxil::InputPrimitive must mirror hlsl::DXIL::InputPrimitive.");

static_assert(static_cast<uint32_t>(PrimitiveTopology::PointList) ==
                      static_cast<uint32_t>(hlsl::DXIL::PrimitiveTopology::PointList) &&
                  static_cast<uint32_t>(PrimitiveTopology::LineList) ==
                      static_cast<uint32_t>(hlsl::DXIL::PrimitiveTopology::LineList) &&
                  static_cast<uint32_t>(PrimitiveTopology::LineStrip) ==
                      static_cast<uint32_t>(hlsl::DXIL::PrimitiveTopology::LineStrip) &&
                  static_cast<uint32_t>(PrimitiveTopology::TriangleList) ==
                      static_cast<uint32_t>(hlsl::DXIL::PrimitiveTopology::TriangleList) &&
                  static_cast<uint32_t>(PrimitiveTopology::TriangleStrip) ==
                      static_cast<uint32_t>(hlsl::DXIL::PrimitiveTopology::TriangleStrip),
              "luisa::dxil::PrimitiveTopology must mirror hlsl::DXIL::PrimitiveTopology.");

static_assert(static_cast<uint32_t>(TessellatorDomain::IsoLine) ==
                      static_cast<uint32_t>(hlsl::DXIL::TessellatorDomain::IsoLine) &&
                  static_cast<uint32_t>(TessellatorDomain::Tri) ==
                      static_cast<uint32_t>(hlsl::DXIL::TessellatorDomain::Tri) &&
                  static_cast<uint32_t>(TessellatorDomain::Quad) ==
                      static_cast<uint32_t>(hlsl::DXIL::TessellatorDomain::Quad),
              "luisa::dxil::TessellatorDomain must mirror hlsl::DXIL::TessellatorDomain.");

static_assert(static_cast<uint32_t>(TessellatorPartitioning::Integer) ==
                      static_cast<uint32_t>(hlsl::DXIL::TessellatorPartitioning::Integer) &&
                  static_cast<uint32_t>(TessellatorPartitioning::Pow2) ==
                      static_cast<uint32_t>(hlsl::DXIL::TessellatorPartitioning::Pow2) &&
                  static_cast<uint32_t>(TessellatorPartitioning::FractionalOdd) ==
                      static_cast<uint32_t>(hlsl::DXIL::TessellatorPartitioning::FractionalOdd) &&
                  static_cast<uint32_t>(TessellatorPartitioning::FractionalEven) ==
                      static_cast<uint32_t>(hlsl::DXIL::TessellatorPartitioning::FractionalEven),
              "luisa::dxil::TessellatorPartitioning must mirror hlsl::DXIL::TessellatorPartitioning.");

static_assert(static_cast<uint32_t>(TessellatorOutputPrimitive::Point) ==
                      static_cast<uint32_t>(hlsl::DXIL::TessellatorOutputPrimitive::Point) &&
                  static_cast<uint32_t>(TessellatorOutputPrimitive::Line) ==
                      static_cast<uint32_t>(hlsl::DXIL::TessellatorOutputPrimitive::Line) &&
                  static_cast<uint32_t>(TessellatorOutputPrimitive::TriangleCW) ==
                      static_cast<uint32_t>(hlsl::DXIL::TessellatorOutputPrimitive::TriangleCW) &&
                  static_cast<uint32_t>(TessellatorOutputPrimitive::TriangleCCW) ==
                      static_cast<uint32_t>(hlsl::DXIL::TessellatorOutputPrimitive::TriangleCCW),
              "luisa::dxil::TessellatorOutputPrimitive must mirror hlsl::DXIL::TessellatorOutputPrimitive.");

static_assert(static_cast<uint32_t>(MeshOutputTopology::Line) ==
                      static_cast<uint32_t>(hlsl::DXIL::MeshOutputTopology::Line) &&
                  static_cast<uint32_t>(MeshOutputTopology::Triangle) ==
                      static_cast<uint32_t>(hlsl::DXIL::MeshOutputTopology::Triangle),
              "luisa::dxil::MeshOutputTopology must mirror hlsl::DXIL::MeshOutputTopology.");

// Core opcode sanity checks (the table itself is mirrored 1:1 from DxilConstants.h).
static_assert(to_uint(DxilOpCode::TempRegLoad) ==
                      static_cast<uint32_t>(hlsl::DXIL::OpCode::TempRegLoad) &&
                  to_uint(DxilOpCode::LoadInput) ==
                      static_cast<uint32_t>(hlsl::DXIL::OpCode::LoadInput) &&
                  to_uint(DxilOpCode::StoreOutput) ==
                      static_cast<uint32_t>(hlsl::DXIL::OpCode::StoreOutput) &&
                  to_uint(DxilOpCode::CreateHandle) ==
                      static_cast<uint32_t>(hlsl::DXIL::OpCode::CreateHandle) &&
                  to_uint(DxilOpCode::CBufferLoadLegacy) ==
                      static_cast<uint32_t>(hlsl::DXIL::OpCode::CBufferLoadLegacy) &&
                  to_uint(DxilOpCode::TextureLoad) ==
                      static_cast<uint32_t>(hlsl::DXIL::OpCode::TextureLoad) &&
                  to_uint(DxilOpCode::TextureStore) ==
                      static_cast<uint32_t>(hlsl::DXIL::OpCode::TextureStore) &&
                  to_uint(DxilOpCode::BufferLoad) ==
                      static_cast<uint32_t>(hlsl::DXIL::OpCode::BufferLoad) &&
                  to_uint(DxilOpCode::BufferStore) ==
                      static_cast<uint32_t>(hlsl::DXIL::OpCode::BufferStore) &&
                  to_uint(DxilOpCode::AtomicBinOp) ==
                      static_cast<uint32_t>(hlsl::DXIL::OpCode::AtomicBinOp) &&
                  to_uint(DxilOpCode::AtomicCompareExchange) ==
                      static_cast<uint32_t>(hlsl::DXIL::OpCode::AtomicCompareExchange) &&
                  to_uint(DxilOpCode::Barrier) ==
                      static_cast<uint32_t>(hlsl::DXIL::OpCode::Barrier) &&
                  to_uint(DxilOpCode::ThreadId) ==
                      static_cast<uint32_t>(hlsl::DXIL::OpCode::ThreadId) &&
                  to_uint(DxilOpCode::RawBufferLoad) ==
                      static_cast<uint32_t>(hlsl::DXIL::OpCode::RawBufferLoad) &&
                  to_uint(DxilOpCode::RawBufferStore) ==
                      static_cast<uint32_t>(hlsl::DXIL::OpCode::RawBufferStore) &&
                  to_uint(DxilOpCode::CreateHandleForLib) ==
                      static_cast<uint32_t>(hlsl::DXIL::OpCode::CreateHandleForLib) &&
                  to_uint(DxilOpCode::AnnotateHandle) ==
                      static_cast<uint32_t>(hlsl::DXIL::OpCode::AnnotateHandle) &&
                  to_uint(DxilOpCode::CreateHandleFromBinding) ==
                      static_cast<uint32_t>(hlsl::DXIL::OpCode::CreateHandleFromBinding) &&
                  to_uint(DxilOpCode::CreateHandleFromHeap) ==
                      static_cast<uint32_t>(hlsl::DXIL::OpCode::CreateHandleFromHeap) &&
                  to_uint(DxilOpCode::NumOpCodes) ==
                      static_cast<uint32_t>(hlsl::DXIL::OpCode::NumOpCodes),
              "luisa::dxil::DxilOpCode must mirror hlsl::DXIL::OpCode.");

namespace {

// ===========================================================================
// Small utilities
// ===========================================================================

//! Owning copy of a possibly non-terminated view (safe to hand to `c_str()`).
[[nodiscard]] luisa::string terminated(luisa::string_view sv) noexcept {
    return luisa::string{sv.data(), sv.size()};
}

[[nodiscard]] luisa::string_view view_of(const luisa::string &s) noexcept {
    return luisa::string_view{s.data(), s.size()};
}

[[nodiscard]] llvm::StringRef string_ref(luisa::string_view sv) noexcept {
    return llvm::StringRef{sv.data(), sv.size()};
}

[[nodiscard]] llvm::StringRef string_ref(const luisa::string &s) noexcept {
    return llvm::StringRef{s.data(), s.size()};
}

[[nodiscard]] std::string std_string(luisa::string_view sv) noexcept {
    return std::string{sv.data(), sv.size()};
}

[[nodiscard]] std::string std_string(const luisa::string &s) noexcept {
    return std::string{s.data(), s.size()};
}

// ===========================================================================
// Diagnostics helpers
// ===========================================================================

void diag(Diagnostics &out, DiagnosticSeverity severity, luisa::string_view message) noexcept {
    detail::append_diag(out, severity, message);
}

void diag_error(Diagnostics &out, luisa::string_view message) noexcept {
    diag(out, DiagnosticSeverity::Error, message);
}

void diag_warning(Diagnostics &out, luisa::string_view message) noexcept {
    diag(out, DiagnosticSeverity::Warning, message);
}

void record_hlsl_exception(Diagnostics &out, luisa::string_view where,
                           const hlsl::Exception &e) noexcept {
    luisa::string message{where.data(), where.size()};
    message.append(": DXC failure");
    // `what()` is itself allowed to raise (see hlsl::DxilModule::TryGetDxilModule),
    // so it is queried defensively.
    try {
        auto *text = e.what();
        if (text != nullptr && *text != '\0') {
            message.append(": ");
            message.append(text);
        } else {
            message.append(luisa::format(" (hr=0x{:08X})", static_cast<uint32_t>(e.hr)));
        }
    } catch (...) {
        message.append(" (unable to retrieve the DXC error message)");
    }
    diag_error(out, view_of(message));
}

[[maybe_unused]] void record_std_exception(Diagnostics &out, luisa::string_view where,
                                           const std::exception &e) noexcept {
    luisa::string message{where.data(), where.size()};
    message.append(": standard library failure");
    try {
        auto *text = e.what();
        if (text != nullptr && *text != '\0') {
            message.append(": ");
            message.append(text);
        }
    } catch (...) {
        message.append(" (unable to retrieve the error message)");
    }
    diag_error(out, view_of(message));
}

[[maybe_unused]] void record_unknown_exception(Diagnostics &out, luisa::string_view where) noexcept {
    luisa::string message{where.data(), where.size()};
    message.append(": unknown failure raised by the DXIL backend");
    diag_error(out, view_of(message));
}

//! Runs `fn` and converts any exception thrown by the vendored DXC code into a
//! diagnostic entry.  This is the single error boundary of the whole facade.
template<typename T, typename F>
[[nodiscard]] T guarded_value(Diagnostics &out, luisa::string_view where,
                              T fallback, F &&fn) noexcept {
    try {
        return fn();
    } catch (const hlsl::Exception &e) {
        record_hlsl_exception(out, where, e);
    } catch (const std::exception &e) {
        record_std_exception(out, where, e);
    } catch (...) {
        record_unknown_exception(out, where);
    }
    return fallback;
}

template<typename F>
void guarded_call(Diagnostics &out, luisa::string_view where, F &&fn) noexcept {
    try {
        fn();
    } catch (const hlsl::Exception &e) {
        record_hlsl_exception(out, where, e);
    } catch (const std::exception &e) {
        record_std_exception(out, where, e);
    } catch (...) {
        record_unknown_exception(out, where);
    }
}

// ===========================================================================
// Public -> DXC enum conversions
// ===========================================================================

[[nodiscard]] hlsl::DXIL::ShaderKind dxil_shader_kind(ShaderKind kind) noexcept {
    return static_cast<hlsl::DXIL::ShaderKind>(static_cast<uint32_t>(kind));
}

[[nodiscard]] hlsl::CompType dxil_comp_type(CompType type) noexcept {
    return hlsl::CompType{static_cast<hlsl::DXIL::ComponentType>(static_cast<uint32_t>(type))};
}

[[nodiscard]] hlsl::InterpolationMode dxil_interpolation_mode(InterpolationMode mode) noexcept {
    return hlsl::InterpolationMode{static_cast<hlsl::DXIL::InterpolationMode>(mode)};
}

[[nodiscard]] hlsl::DXIL::SemanticKind dxil_semantic_kind(SemanticKind kind) noexcept {
    return static_cast<hlsl::DXIL::SemanticKind>(static_cast<uint32_t>(kind));
}

[[nodiscard]] hlsl::DXIL::ResourceKind dxil_resource_kind(ResourceKind kind) noexcept {
    return static_cast<hlsl::DXIL::ResourceKind>(static_cast<uint32_t>(kind));
}

[[nodiscard]] hlsl::DXIL::SamplerKind dxil_sampler_kind(SamplerKind kind) noexcept {
    return static_cast<hlsl::DXIL::SamplerKind>(static_cast<uint32_t>(kind));
}

[[nodiscard]] hlsl::DXIL::SubobjectKind dxil_subobject_kind(SubobjectKind kind) noexcept {
    return static_cast<hlsl::DXIL::SubobjectKind>(static_cast<uint32_t>(kind));
}

[[nodiscard]] hlsl::DXIL::InputPrimitive dxil_input_primitive(InputPrimitive primitive) noexcept {
    return static_cast<hlsl::DXIL::InputPrimitive>(static_cast<uint32_t>(primitive));
}

[[nodiscard]] hlsl::DXIL::PrimitiveTopology dxil_primitive_topology(PrimitiveTopology topology) noexcept {
    return static_cast<hlsl::DXIL::PrimitiveTopology>(static_cast<uint32_t>(topology));
}

[[nodiscard]] hlsl::DXIL::TessellatorDomain dxil_tessellator_domain(TessellatorDomain domain) noexcept {
    return static_cast<hlsl::DXIL::TessellatorDomain>(static_cast<uint32_t>(domain));
}

[[nodiscard]] hlsl::DXIL::TessellatorPartitioning dxil_tessellator_partitioning(TessellatorPartitioning partitioning) noexcept {
    return static_cast<hlsl::DXIL::TessellatorPartitioning>(static_cast<uint32_t>(partitioning));
}

[[nodiscard]] hlsl::DXIL::TessellatorOutputPrimitive dxil_tessellator_output_primitive(TessellatorOutputPrimitive primitive) noexcept {
    return static_cast<hlsl::DXIL::TessellatorOutputPrimitive>(static_cast<uint32_t>(primitive));
}

[[nodiscard]] hlsl::DXIL::MeshOutputTopology dxil_mesh_topology(MeshOutputTopology topology) noexcept {
    return static_cast<hlsl::DXIL::MeshOutputTopology>(static_cast<uint32_t>(topology));
}

[[nodiscard]] hlsl::OP::OpCode dxil_op_code(DxilOpCode op) noexcept {
    return static_cast<hlsl::OP::OpCode>(to_uint(op));
}

[[nodiscard]] llvm::AtomicRMWInst::BinOp llvm_atomic_bin_op(AtomicOp op) noexcept {
    switch (op) {
        case AtomicOp::Add: return llvm::AtomicRMWInst::Add;
        case AtomicOp::And: return llvm::AtomicRMWInst::And;
        case AtomicOp::Or: return llvm::AtomicRMWInst::Or;
        case AtomicOp::Xor: return llvm::AtomicRMWInst::Xor;
        case AtomicOp::IMin: return llvm::AtomicRMWInst::Min;
        case AtomicOp::IMax: return llvm::AtomicRMWInst::Max;
        case AtomicOp::UMin: return llvm::AtomicRMWInst::UMin;
        case AtomicOp::UMax: return llvm::AtomicRMWInst::UMax;
        case AtomicOp::Exchange: return llvm::AtomicRMWInst::Xchg;
    }
    return llvm::AtomicRMWInst::Add;
}

[[nodiscard]] llvm::AtomicOrdering llvm_atomic_ordering(AtomicOrdering ordering) noexcept {
    switch (ordering) {
        case AtomicOrdering::Monotonic: return llvm::AtomicOrdering::Monotonic;
        case AtomicOrdering::Acquire: return llvm::AtomicOrdering::Acquire;
        case AtomicOrdering::Release: return llvm::AtomicOrdering::Release;
        case AtomicOrdering::AcquireRelease: return llvm::AtomicOrdering::AcquireRelease;
        case AtomicOrdering::SequentiallyConsistent: return llvm::AtomicOrdering::SequentiallyConsistent;
    }
    return llvm::AtomicOrdering::Monotonic;
}

[[nodiscard]] llvm::GlobalValue::LinkageTypes llvm_linkage(Linkage linkage) noexcept {
    switch (linkage) {
        case Linkage::External: return llvm::GlobalValue::ExternalLinkage;
        case Linkage::Internal: return llvm::GlobalValue::InternalLinkage;
        case Linkage::Private: return llvm::GlobalValue::PrivateLinkage;
    }
    return llvm::GlobalValue::InternalLinkage;
}

//! Union of two fast-math flag sets (used to fold the builder default into the
//! per-instruction flags).
[[nodiscard]] llvm::FastMathFlags merge_fast_math_flags(llvm::FastMathFlags a,
                                                        llvm::FastMathFlags b) noexcept {
    llvm::FastMathFlags out;
    if (a.unsafeAlgebra() || b.unsafeAlgebra()) { out.setUnsafeAlgebra(); }
    if (a.noNaNs() || b.noNaNs()) { out.setNoNaNs(); }
    if (a.noInfs() || b.noInfs()) { out.setNoInfs(); }
    if (a.noSignedZeros() || b.noSignedZeros()) { out.setNoSignedZeros(); }
    if (a.allowReciprocal() || b.allowReciprocal()) { out.setAllowReciprocal(); }
    return out;
}

[[nodiscard]] llvm::FastMathFlags llvm_fast_math_flags(FastMathFlags flags) noexcept {
    llvm::FastMathFlags out;
    if (flags.unsafe_algebra) { out.setUnsafeAlgebra(); }
    if (flags.no_nans) { out.setNoNaNs(); }
    if (flags.no_infs) { out.setNoInfs(); }
    if (flags.no_signed_zeros) { out.setNoSignedZeros(); }
    if (flags.allow_reciprocal) { out.setAllowReciprocal(); }
    return out;
}

//! Default validator version reported to the DXIL metadata (`dx.valver`).
//! `DxilModule::GetMinValidatorVersion()` (used by
//! `UpgradeToMinValidatorVersion()`) lifts this as soon as a feature requires
//! more, e.g. ray tracing tier 1.1 -> 1.5 or DXR subobjects -> 1.4.
constexpr uint32_t kMaxDefaultValidatorMinor = 8u;

//! One-based handle table bound to a single builder instance.
template<typename T>
class HandleTable {

private:
    luisa::vector<T *> _entries;

public:
    [[nodiscard]] T *get(uint32_t id) const noexcept {
        return (id == 0u || id > _entries.size()) ? nullptr : _entries[id - 1u];
    }

    [[nodiscard]] uint32_t push(T *entry) noexcept {
        if (entry == nullptr) { return 0u; }
        _entries.push_back(entry);
        return static_cast<uint32_t>(_entries.size());
    }

    [[nodiscard]] uint32_t size() const noexcept { return static_cast<uint32_t>(_entries.size()); }
    [[nodiscard]] bool empty() const noexcept { return _entries.empty(); }
};

}// namespace

}// namespace luisa::dxil

namespace luisa::dxil {

// ===========================================================================
// Builder::Impl
// ===========================================================================

struct Builder::Impl {

    // --- target configuration -------------------------------------------
    ShaderModel model{};
    const hlsl::ShaderModel *dxil_shader_model{nullptr};
    bool model_valid{false};
    luisa::string data_layout{};
    bool data_layout_explicit{false};
    bool use_min_precision{true};
    bool disable_math_refactoring{false};
    const char *denorm_value{nullptr};// hlsl::DXIL::kFP32DenormValue*String
    uint32_t validator_major{1u};
    uint32_t validator_minor{0u};
    bool built{false};

    // --- LLVM ------------------------------------------------------------
    luisa::unique_ptr<llvm::LLVMContext> context;
    luisa::unique_ptr<llvm::Module> module;
    luisa::unique_ptr<llvm::IRBuilder<>> ir;
    hlsl::DxilModule *dxil{nullptr};

    llvm::BasicBlock *current_block{nullptr};
    BlockId current_block_id{};
    llvm::FastMathFlags default_fmf{};

    // --- handle tables ---------------------------------------------------
    HandleTable<llvm::Type> types;
    HandleTable<llvm::Value> values;
    HandleTable<llvm::Function> functions;
    HandleTable<llvm::BasicBlock> blocks;

    // --- resources (ResourceId is one-based) ------------------------------
    struct ResourceEntry {
        ResourceClass res_class{ResourceClass::Invalid};
        uint32_t index{0u};// index inside DxilModule's per-class vector
        llvm::GlobalVariable *global{nullptr};
        llvm::Type *element_type{nullptr};// struct type stored inside `global`
        uint32_t range_size{1u};
    };
    luisa::vector<ResourceEntry> resources;

    // --- library entry points (DxilEntryPropsMap cannot be inserted into) --
    struct SignatureBook {
        luisa::vector<SignatureElementDesc> input;
        luisa::vector<SignatureElementDesc> output;
        luisa::vector<SignatureElementDesc> patch;
    };
    struct LibraryEntry {
        llvm::Function *function{nullptr};
        hlsl::DxilFunctionProps props;
        SignatureBook signatures;
    };
    luisa::vector<LibraryEntry> library_entries;
    llvm::Function *library_signature_target{nullptr};
    bool signatures_packed{false};

    // --- diagnostics ------------------------------------------------------
    Diagnostics diagnostics;

    Impl(ShaderModel target, luisa::string_view module_name) noexcept
        : model{target} {

        context = luisa::make_unique<llvm::LLVMContext>();
        module = luisa::make_unique<llvm::Module>(string_ref(module_name), *context);
        ir = luisa::make_unique<llvm::IRBuilder<>>(*context);

        module->setTargetTriple("dxil-ms-dx");
        data_layout = luisa::string{default_data_layout().data(), default_data_layout().size()};
        module->setDataLayout(string_ref(data_layout));

        // Resolve the DXC shader model.  `ShaderModel::Get` returns the shared
        // "invalid" singleton for unknown targets; anything that is not a valid
        // 6.x DXIL profile is reported as a builder-time error and leaves the
        // builder without a DxilModule (every later call then fails cleanly).
        dxil_shader_model = hlsl::ShaderModel::Get(dxil_shader_kind(target.kind),
                                                  target.major, target.minor);
        if (dxil_shader_model == nullptr ||
            !dxil_shader_model->IsValid() ||
            !dxil_shader_model->IsValidForDxil() ||
            dxil_shader_model->GetKind() != dxil_shader_kind(target.kind)) {
            dxil_shader_model = nullptr;
            diag_error(diagnostics,
                       luisa::format("Builder: unsupported shader model '{}' (valid DXIL targets are "
                                     "cs/vs/ps/gs/hs/ds/ms/as/lib/node 6.x)",
                                     hlsl::ShaderModel::GetKindName(dxil_shader_kind(target.kind))));
            return;
        }
        model_valid = true;

        // DXC semantics: below SM 6.2 the only 16-bit mode is min precision,
        // while SM 6.2+ defaults to native 16-bit types (`-enable-16bit-types`).
        // The data layout must stay consistent with the choice: min precision
        // pairs with hlsl::DXIL::kLegacyLayoutString, native 16-bit with
        // hlsl::DXIL::kNewLayoutString (the layout reported by
        // Builder::default_data_layout()).
        use_min_precision = !model.at_least(6u, 2u);
        update_data_layout_for_precision();

        // Default validator version: 1.(minor of the target profile), clamped to
        // the highest version this plan commits to.  DxilModule::
        // UpgradeToMinValidatorVersion() (run by the low-level pipeline) lifts
        // it further when the shader actually requires it.
        // DXC defaults to the newest validator it knows (`-validator-version` left
        // unspecified); matching that keeps the emitted parts identical to
        // dxc.exe, e.g. the HASH part is only emitted for validator 1.5+.
        validator_major = 1u;
        validator_minor = kMaxDefaultValidatorMinor;

        // Mirror DxilGenerationPass: create the (empty) DxilModule, then apply
        // the shader model.  SetShaderModel() initializes `m_pOP` and
        // `m_pTypeSystem` with the requested precision mode and creates the
        // single `nullptr`-keyed DxilEntryProps used by non-library profiles.
        dxil = &module->GetOrCreateDxilModule(/*skipInit=*/true);
        dxil->SetShaderModel(dxil_shader_model, use_min_precision);
        dxil->SetValidatorVersion(validator_major, validator_minor);
    }

    // -------------------------------------------------------------------
    // configuration helpers
    // -------------------------------------------------------------------

    //! Keep the module data layout consistent with the precision mode unless the
    //! caller pinned one explicitly (`Builder::set_data_layout`).
    void update_data_layout_for_precision() noexcept {
        if (data_layout_explicit) { return; }
        auto text = use_min_precision
                        ? luisa::string_view{hlsl::DXIL::kLegacyLayoutString,
                                             std::strlen(hlsl::DXIL::kLegacyLayoutString)}
                        : luisa::string_view{hlsl::DXIL::kNewLayoutString,
                                             std::strlen(hlsl::DXIL::kNewLayoutString)};
        data_layout = luisa::string{text.data(), text.size()};
        if (module != nullptr) {
            module->setDataLayout(string_ref(data_layout));
        }
    }

    [[nodiscard]] bool is_library() const noexcept {
        return model_valid && dxil_shader_model != nullptr && dxil_shader_model->IsLib();
    }

    // -------------------------------------------------------------------
    // diagnostics
    // -------------------------------------------------------------------

    void error(luisa::string_view message) noexcept { diag_error(diagnostics, message); }
    void warning(luisa::string_view message) noexcept { diag_warning(diagnostics, message); }

    [[nodiscard]] bool require_module(luisa::string_view where) noexcept {
        if (dxil == nullptr || !model_valid) {
            luisa::string message{where.data(), where.size()};
            message.append(": the builder has no valid DxilModule (invalid shader model)");
            error(view_of(message));
            return false;
        }
        return true;
    }

    // -------------------------------------------------------------------
    // handle tables
    // -------------------------------------------------------------------

    [[nodiscard]] llvm::Type *type(TypeId id) const noexcept { return types.get(id.id); }
    [[nodiscard]] llvm::Value *value(ValueId id) const noexcept { return values.get(id.id); }
    [[nodiscard]] llvm::Function *function(FunctionId id) const noexcept { return functions.get(id.id); }
    [[nodiscard]] llvm::BasicBlock *block(BlockId id) const noexcept { return blocks.get(id.id); }

    [[nodiscard]] TypeId push_type(llvm::Type *ty) noexcept {
        return TypeId{types.push(ty)};
    }
    [[nodiscard]] ValueId push_value(llvm::Value *val) noexcept {
        return ValueId{values.push(val)};
    }

    // -------------------------------------------------------------------
    // insertion point
    // -------------------------------------------------------------------

    [[nodiscard]] bool has_insert_point(luisa::string_view where) noexcept {
        if (current_block == nullptr) {
            luisa::string message{where.data(), where.size()};
            message.append(": no basic block is selected (call set_build_point first)");
            error(view_of(message));
            return false;
        }
        return true;
    }

    [[nodiscard]] bool is_current_block_terminated() const noexcept {
        return current_block != nullptr && current_block->getTerminator() != nullptr;
    }

    [[nodiscard]] bool require_open_block(luisa::string_view where) noexcept {
        if (!has_insert_point(where)) { return false; }
        if (is_current_block_terminated()) {
            luisa::string message{where.data(), where.size()};
            message.append(": the current basic block is already terminated");
            error(view_of(message));
            return false;
        }
        return true;
    }

    void set_build_point(llvm::BasicBlock *bb, BlockId id) noexcept {
        current_block = bb;
        current_block_id = id;
        if (ir != nullptr) {
            if (bb != nullptr) {
                ir->SetInsertPoint(bb);
            } else {
                ir->ClearInsertionPoint();
            }
        }
    }

    // -------------------------------------------------------------------
    // LLVM constants (through hlsl::OP so that cached overloads stay valid)
    // -------------------------------------------------------------------

    [[nodiscard]] llvm::ConstantInt *i1(bool v) noexcept {
        return llvm::ConstantInt::get(llvm::Type::getInt1Ty(*context), v ? 1u : 0u);
    }
    [[nodiscard]] llvm::ConstantInt *i8(uint8_t v) noexcept {
        return llvm::ConstantInt::get(llvm::Type::getInt8Ty(*context), v);
    }
    [[nodiscard]] llvm::ConstantInt *i32(uint32_t v) noexcept {
        return llvm::ConstantInt::get(llvm::Type::getInt32Ty(*context), v);
    }
    [[nodiscard]] llvm::UndefValue *undef_i32() noexcept {
        return llvm::UndefValue::get(llvm::Type::getInt32Ty(*context));
    }
    [[nodiscard]] llvm::UndefValue *undef(llvm::Type *ty) noexcept {
        return llvm::UndefValue::get(ty);
    }

    //! Validates that `id` refers to an i32 value, reporting a diagnostic
    //! otherwise.
    [[nodiscard]] llvm::Value *i32_operand(ValueId id, luisa::string_view where,
                                           luisa::string_view what) noexcept {
        auto *operand = value(id);
        if (operand == nullptr || !operand->getType()->isIntegerTy(32u)) {
            luisa::string message{where.data(), where.size()};
            message.append(": ");
            message.append(what.data(), what.size());
            message.append(" must be an i32 value");
            error(view_of(message));
            return nullptr;
        }
        return operand;
    }

    // -------------------------------------------------------------------
    // entry properties
    // -------------------------------------------------------------------

    //! `DxilFunctionProps` of the (single) non-library entry point.  Works both
    //! before and after `Builder::set_entry_function`, because DxilModule keys
    //! the property map by `nullptr` until `SetEntryFunction` moves it.
    [[nodiscard]] hlsl::DxilFunctionProps *non_library_props() noexcept {
        if (dxil == nullptr) { return nullptr; }
        if (auto *entry = dxil->GetEntryFunction()) {
            if (dxil->HasDxilEntryProps(entry)) {
                return &dxil->GetDxilFunctionProps(entry);
            }
        }
        if (dxil->HasDxilEntryProps(nullptr)) {
            return &dxil->GetDxilFunctionProps(nullptr);
        }
        return nullptr;
    }

    //! Initializes the staged stage properties for the single entry point.
    //! Returns nullptr (and records an error) when not applicable.
    [[nodiscard]] hlsl::DxilFunctionProps *stage_non_library_props(luisa::string_view where,
                                                                   ShaderKind expected_kind) noexcept {
        if (!require_module(where)) { return nullptr; }
        if (is_library()) {
            luisa::string message{where.data(), where.size()};
            message.append(": stage properties are set per entry point for library profiles "
                           "(use set_ray_tracing_entry_props)");
            error(view_of(message));
            return nullptr;
        }
        auto *props = non_library_props();
        if (props == nullptr) {
            luisa::string message{where.data(), where.size()};
            message.append(": the entry point properties are not available");
            error(view_of(message));
            return nullptr;
        }
        if (dxil_shader_model->GetKind() != dxil_shader_kind(expected_kind)) {
            luisa::string message{where.data(), where.size()};
            message.append(luisa::format(": the entry point is '{}', not '{}'",
                                         dxil_shader_model->GetName(),
                                         hlsl::ShaderModel::GetKindName(dxil_shader_kind(expected_kind))));
            error(view_of(message));
            return nullptr;
        }
        props->shaderKind = dxil_shader_kind(expected_kind);
        return props;
    }

    //! Pushes the staged ShaderProps of the single entry point into DxilModule
    //! bookkeeping (geometry-shader stream mask, early-depth-stencil flag, ...).
    void commit_non_library_props() noexcept {
        if (dxil == nullptr || is_library()) { return; }
        auto *props = non_library_props();
        if (props == nullptr) { return; }
        dxil->SetShaderProperties(props);
    }

    // -------------------------------------------------------------------
    // library entry point properties
    // -------------------------------------------------------------------

    [[nodiscard]] LibraryEntry *find_library_entry(const llvm::Function *fn) noexcept {
        for (auto &entry : library_entries) {
            if (entry.function == fn) { return &entry; }
        }
        return nullptr;
    }

    //! Rebuilds the whole `DxilEntryPropsMap` from the staged library entries.
    //! DxilModule only exposes `ResetEntryPropsMap`, so inserting a new library
    //! entry requires replaying every previously registered entry together with
    //! its I/O signature elements.
    void rebuild_library_entry_props(luisa::string_view where) noexcept {
        if (dxil == nullptr) { return; }
        hlsl::DxilEntryPropsMap map;
        for (auto &entry : library_entries) {
            // DxilEntryPropsMap is a std::unordered_map of std::unique_ptr, while
            // luisa::unique_ptr is EASTL based, so a std::unique_ptr is built here.
            std::unique_ptr<hlsl::DxilEntryProps> props{
                new hlsl::DxilEntryProps(entry.props, use_min_precision)};
            auto span_of = [](const luisa::vector<SignatureElementDesc> &descs) noexcept {
                return luisa::span<const SignatureElementDesc>{descs.data(), descs.size()};
            };
            replay_signature(props->sig.InputSignature, span_of(entry.signatures.input), where);
            replay_signature(props->sig.OutputSignature, span_of(entry.signatures.output), where);
            replay_signature(props->sig.PatchConstOrPrimSignature, span_of(entry.signatures.patch), where);
            map[entry.function] = std::move(props);
        }
        dxil->ResetEntryPropsMap(std::move(map));
        // Packed locations are lost by the rebuild (the signatures are
        // reconstructed from descriptors); the caller has to pack again.
        signatures_packed = false;
    }

    // -------------------------------------------------------------------
    // signatures
    // -------------------------------------------------------------------

    //! The signature bundle that `add_*_signature_element` targets.
    [[nodiscard]] hlsl::DxilEntrySignature *entry_signature(luisa::string_view where) noexcept {
        if (!require_module(where)) { return nullptr; }
        const llvm::Function *key = nullptr;
        bool found = false;
        if (auto *entry = dxil->GetEntryFunction()) {
            if (dxil->HasDxilEntryProps(entry)) {
                key = entry;
                found = true;
            }
        }
        if (!found && dxil->HasDxilEntryProps(nullptr)) {
            key = nullptr;
            found = true;
        }
        if (!found && library_signature_target != nullptr &&
            dxil->HasDxilEntryProps(library_signature_target)) {
            key = library_signature_target;
            found = true;
        }
        if (!found) {
            luisa::string message{where.data(), where.size()};
            message.append(": no entry point properties are available for signatures");
            error(view_of(message));
            return nullptr;
        }
        return &dxil->GetDxilEntrySignature(key);
    }

    //! Appends one element to a DxilSignature.  Returns the element ID, or
    //! `UINT32_MAX` on failure.
    [[nodiscard]] uint32_t append_signature_element(hlsl::DxilSignature &sig,
                                                    const SignatureElementDesc &desc,
                                                    luisa::string_view where) noexcept {
        auto *element = sig.CreateElement().release();// ownership transferred below
        if (element == nullptr) { return UINT32_MAX; }
        std::unique_ptr<hlsl::DxilSignatureElement> holder{element};
        holder->Initialize(string_ref(desc.semantic_name),
                           dxil_comp_type(desc.comp_type),
                           dxil_interpolation_mode(desc.interp_mode),
                           desc.rows, desc.cols,
                           desc.start_row, desc.start_col,
                           hlsl::DxilSignatureElement::kUndefinedID,
                             // A single-entry index vector matches what HLSignatureLower
                             // produces for a non-matrix element.
                             std::vector<unsigned>{desc.semantic_index});
        if (desc.kind != SemanticKind::Arbitrary) {
            holder->SetKind(dxil_semantic_kind(desc.kind));
        }
        holder->SetOutputStream(desc.stream);
        // `AppendElement` assigns the element ID (its index) when asked to.
        unsigned id = sig.AppendElement(std::move(holder), /*bSetID=*/true);
        (void)where;
        return id;
    }

    void replay_signature(hlsl::DxilSignature &sig,
                          luisa::span<const SignatureElementDesc> descs,
                          luisa::string_view where) noexcept {
        for (const auto &desc : descs) {
            (void)append_signature_element(sig, desc, where);
        }
    }

    // -------------------------------------------------------------------
    // DXIL operation emission
    // -------------------------------------------------------------------

    //! Verifies `args` against the DXIL operation signature, then emits the
    //! call with the i32 opcode argument prepended.
    [[nodiscard]] llvm::Value *emit_dxil_op(hlsl::OP::OpCode op, llvm::Type *overload_type,
                                            llvm::ArrayRef<llvm::Value *> args,
                                            luisa::string_view where,
                                            const llvm::Twine &name = "") noexcept {
        if (dxil == nullptr || !model_valid) {
            error(where);
            return nullptr;
        }
        if (!hlsl::OP::IsValidOpCode(op)) {
            luisa::string message{where.data(), where.size()};
            message.append(luisa::format(": invalid DXIL opcode {}", static_cast<uint32_t>(op)));
            error(view_of(message));
            return nullptr;
        }
        if (overload_type == nullptr) {
            luisa::string message{where.data(), where.size()};
            message.append(": missing overload type");
            error(view_of(message));
            return nullptr;
        }
        if (!hlsl::OP::IsOverloadLegal(op, overload_type)) {
            luisa::string message{where.data(), where.size()};
            message.append(luisa::format(": illegal overload for '{}'",
                                         hlsl::OP::GetOpCodeName(op)));
            error(view_of(message));
            return nullptr;
        }
        auto *op_object = dxil->GetOP();
        auto *callee = op_object->GetOpFunc(op, overload_type);
        if (callee == nullptr) {
            luisa::string message{where.data(), where.size()};
            message.append(luisa::format(": failed to create the '{}' intrinsic",
                                         hlsl::OP::GetOpCodeName(op)));
            error(view_of(message));
            return nullptr;
        }
        if (!require_open_block(where)) { return nullptr; }
        auto *fn_type = callee->getFunctionType();
        if (fn_type->getNumParams() != args.size() + 1u) {
            luisa::string message{where.data(), where.size()};
            message.append(luisa::format(": '{}' expects {} operand(s), got {}",
                                         hlsl::OP::GetOpCodeName(op),
                                         fn_type->getNumParams() - 1u, args.size()));
            error(view_of(message));
            return nullptr;
        }
        llvm::SmallVector<llvm::Value *, 16> llvm_args;
        llvm_args.reserve(args.size() + 1u);
        llvm_args.push_back(i32(static_cast<uint32_t>(op)));
        for (size_t i = 0u; i < args.size(); i++) {
            auto *arg = args[i];
            if (arg == nullptr) {
                luisa::string message{where.data(), where.size()};
                message.append(luisa::format(": invalid operand #{} for '{}'", i,
                                             hlsl::OP::GetOpCodeName(op)));
                error(view_of(message));
                return nullptr;
            }
            auto *expected = fn_type->getParamType(static_cast<unsigned>(i + 1u));
            if (arg->getType() != expected) {
                luisa::string message{where.data(), where.size()};
                message.append(luisa::format(": operand #{} of '{}' has a mismatched type", i,
                                             hlsl::OP::GetOpCodeName(op)));
                error(view_of(message));
                return nullptr;
            }
            llvm_args.push_back(arg);
        }
        auto *call = ir->CreateCall(callee, llvm_args);
        // Naming a value-producing dx.op call only affects readability, but a
        // *void* call would be inserted into the function value symbol table
        // without an entry in the value enumerator, which corrupts the emitted
        // bitcode (DXC leaves every dx.op call unnamed for the same reason).
        if (!call->getType()->isVoidTy() && !name.isTriviallyEmpty()) {
            call->setName(name);
        }
        return call;
    }
};

// ===========================================================================
// Lifecycle
// ===========================================================================

Builder::Builder(ShaderModel model, luisa::string_view module_name) noexcept
    : _impl{luisa::make_unique<Impl>(model, module_name)} {
    guarded_call(_impl->diagnostics, "Builder::Builder", [this] {
        detail::ensure_dxil_runtime_initialized();
        if (_impl->dxil == nullptr) { return; }
        // Fail fast on targets the vendored backend cannot represent.
        if (_impl->dxil->GetShaderModel() == nullptr) {
            _impl->error("Builder: the DXIL module has no shader model");
        }
    });
}

Builder::~Builder() noexcept = default;

Builder::Builder(Builder &&) noexcept = default;

Builder &Builder::operator=(Builder &&) noexcept = default;

// ===========================================================================
// 4.1 Lifecycle & target configuration
// ===========================================================================

ShaderModel Builder::shader_model() const noexcept {
    return _impl == nullptr ? ShaderModel{} : _impl->model;
}

luisa::string_view Builder::default_data_layout() noexcept {
    // Canonical DXIL data layout with native low-precision types
    // (hlsl::DXIL::kNewLayoutString).
    return luisa::string_view{hlsl::DXIL::kNewLayoutString,
                              std::strlen(hlsl::DXIL::kNewLayoutString)};
}

void Builder::set_validator_version(uint32_t major, uint32_t minor) noexcept {
    guarded_call(_impl->diagnostics, "Builder::set_validator_version", [this, major, minor] {
        if (!_impl->require_module("Builder::set_validator_version")) { return; }
        if (major != 1u) {
            _impl->error(luisa::format("Builder::set_validator_version: unsupported validator major "
                                       "version {}",
                                       major));
            return;
        }
        _impl->validator_major = major;
        _impl->validator_minor = minor;
        _impl->dxil->SetValidatorVersion(major, minor);
    });
}

void Builder::set_use_min_precision(bool enable) noexcept {
    guarded_call(_impl->diagnostics, "Builder::set_use_min_precision", [this, enable] {
        if (!_impl->require_module("Builder::set_use_min_precision")) { return; }
        if (!enable && !_impl->model.at_least(6u, 2u)) {
            _impl->warning("Builder::set_use_min_precision: native 16-bit types require shader model 6.2+");
        }
        if (_impl->use_min_precision == enable) { return; }
        _impl->use_min_precision = enable;
        _impl->update_data_layout_for_precision();
        // DxilModule::SetShaderModel is the only public way to switch the
        // precision mode of `OP` and `DxilTypeSystem` consistently, but it also
        // recreates the entry properties and drops the serialized root
        // signature.  Only do that while the module is still pristine;
        // afterwards reconfigure the two subsystems in place.
        auto *dm = _impl->dxil;
        // Re-initializing through SetShaderModel is only safe while nothing has
        // been accumulated yet (it recreates the entry properties).
        bool pristine = dm->GetEntryFunction() == nullptr &&
                        _impl->library_entries.empty() &&
                        dm->GetSerializedRootSignature().empty();
        // DxilModule::Get*Signature() indexes the entry-property map, which only
        // holds a `nullptr` key for non-library profiles.
        if (!_impl->is_library()) {
            pristine = pristine &&
                       dm->GetInputSignature().GetElements().empty() &&
                       dm->GetOutputSignature().GetElements().empty() &&
                       dm->GetPatchConstOrPrimSignature().GetElements().empty();
        }
        if (!_impl->is_library() && dm->HasDxilEntryProps(nullptr)) {
            const auto &props = dm->GetDxilFunctionProps(nullptr);
            pristine = pristine && props.numThreads[0] == 0u && props.numThreads[1] == 0u &&
                       props.numThreads[2] == 0u;
        }
        if (pristine) {
            dm->SetShaderModel(dm->GetShaderModel(), enable);
        } else {
            dm->GetOP()->InitWithMinPrecision(enable);
            dm->GetTypeSystem().SetMinPrecision(enable);
            _impl->warning("Builder::set_use_min_precision: requested after the module was "
                           "populated; the DXIL metadata may still carry the previous precision mode");
        }
    });
}

void Builder::set_disable_math_refactoring(bool disable) noexcept {
    guarded_call(_impl->diagnostics, "Builder::set_disable_math_refactoring", [this, disable] {
        if (!_impl->require_module("Builder::set_disable_math_refactoring")) { return; }
        auto *dm = _impl->dxil;
        _impl->disable_math_refactoring = disable;
        // `DxilModule::IsPrecise()` short-circuits on the
        // DisableMathRefactoring shader flag, which is exactly the DXC switch
        // for "no algebraic refactoring of floating point math".
        dm->m_ShaderFlags.SetDisableMathRefactoring(disable);
        if (!disable) { return; }
        // Make the intent robust against flag recollection: every already
        // emitted floating point instruction is additionally marked precise,
        // and the builder stops attaching fast-math flags.
        _impl->default_fmf = llvm::FastMathFlags{};
        _impl->ir->SetFastMathFlags(_impl->default_fmf);
        for (auto &function : *_impl->module) {
            if (function.isDeclaration()) { continue; }
            for (auto &block : function) {
                for (auto &instruction : block) {
                    if (llvm::isa<llvm::FPMathOperator>(&instruction)) {
                        hlsl::DxilMDHelper::MarkPrecise(&instruction);
                        hlsl::DxilModule::SetPreciseFastMathFlags(&instruction);
                    }
                }
            }
        }
    });
}

void Builder::set_all_resources_bound(bool enable) noexcept {
    guarded_call(_impl->diagnostics, "Builder::set_all_resources_bound", [this, enable] {
        if (!_impl->require_module("Builder::set_all_resources_bound")) { return; }
        _impl->dxil->SetAllResourcesBound(enable);
    });
}

void Builder::set_resources_may_alias(bool enable) noexcept {
    guarded_call(_impl->diagnostics, "Builder::set_resources_may_alias", [this, enable] {
        if (!_impl->require_module("Builder::set_resources_may_alias")) { return; }
        _impl->dxil->SetResMayAlias(enable);
    });
}

void Builder::set_denorm_mode(DenormMode mode) noexcept {
    guarded_call(_impl->diagnostics, "Builder::set_denorm_mode", [this, mode] {
        if (!_impl->require_module("Builder::set_denorm_mode")) { return; }
        // The float32 denormal mode is carried as a function attribute string
        // (DXIL::kFP32DenormKindString) on every function, exactly like Clang
        // emits it for `-denorm`.
        const char *value = nullptr;
        switch (mode) {
            case DenormMode::Any: value = hlsl::DXIL::kFP32DenormValueAnyString; break;
            case DenormMode::Preserve: value = hlsl::DXIL::kFP32DenormValuePreserveString; break;
            case DenormMode::FTZ: value = hlsl::DXIL::kFP32DenormValueFtzString; break;
        }
        if (value == nullptr) {
            _impl->error("Builder::set_denorm_mode: invalid mode");
            return;
        }
        // Remembered so that functions created later carry the same attribute.
        _impl->denorm_value = value;
        for (auto &fn : *_impl->module) {
            fn.addFnAttr(hlsl::DXIL::kFP32DenormKindString, value);
        }
    });
}

void Builder::set_auto_binding_space(uint32_t space) noexcept {
    guarded_call(_impl->diagnostics, "Builder::set_auto_binding_space", [this, space] {
        if (!_impl->require_module("Builder::set_auto_binding_space")) { return; }
        if (!_impl->is_library()) {
            _impl->warning("Builder::set_auto_binding_space: automatic binding only applies to library profiles");
        }
        _impl->dxil->SetAutoBindingSpace(space);
    });
}

void Builder::set_data_layout(luisa::string_view dl) noexcept {
    guarded_call(_impl->diagnostics, "Builder::set_data_layout", [this, dl] {
        if (dl.empty()) {
            _impl->data_layout_explicit = false;
            _impl->update_data_layout_for_precision();
            return;
        }
        _impl->data_layout = luisa::string{dl.data(), dl.size()};
        _impl->data_layout_explicit = true;
        if (_impl->module != nullptr) {
            _impl->module->setDataLayout(string_ref(_impl->data_layout));
        }
    });
}// ===========================================================================
// 4.1 Entry point & stage properties
// ===========================================================================

void Builder::set_entry_function(FunctionId fn, luisa::string_view export_name) noexcept {
    guarded_call(_impl->diagnostics, "Builder::set_entry_function", [this, fn, export_name] {
        if (!_impl->require_module("Builder::set_entry_function")) { return; }
        auto *function = _impl->function(fn);
        if (function == nullptr) {
            _impl->error("Builder::set_entry_function: invalid function handle");
            return;
        }
        if (_impl->is_library()) {
            _impl->error("Builder::set_entry_function: library profiles export multiple entry points; "
                         "use set_ray_tracing_entry_props instead");
            return;
        }
        if (function->empty()) {
            _impl->error("Builder::set_entry_function: the entry point must be a definition");
            return;
        }
        auto *dm = _impl->dxil;
        // DxilModule::SetEntryFunction moves the single DxilEntryProps (with its
        // already accumulated entry signature) from the `nullptr` key to `fn`, so
        // calling this before or after the stage properties is equally valid.
        dm->SetEntryFunction(function);
        auto name = export_name.empty()
                        ? luisa::string{function->getName().data(), function->getName().size()}
                        : luisa::string{export_name.data(), export_name.size()};
        dm->SetEntryFunctionName(std_string(name));
        // DXIL entry points are externally visible and must not unwind.
        function->setLinkage(llvm::GlobalValue::ExternalLinkage);
        function->addFnAttr(llvm::Attribute::NoUnwind);
    });
}

void Builder::set_compute_props(luisa::uint3 num_threads,
                                luisa::optional<WaveSize> wave_size) noexcept {
    set_compute_props(num_threads.x, num_threads.y, num_threads.z, wave_size);
}

void Builder::set_compute_props(uint32_t num_threads_x, uint32_t num_threads_y,
                                uint32_t num_threads_z,
                                luisa::optional<WaveSize> wave_size) noexcept {
    guarded_call(_impl->diagnostics, "Builder::set_compute_props",
                 [this, num_threads_x, num_threads_y, num_threads_z, wave_size] {
                     auto *props = _impl->stage_non_library_props(
                         "Builder::set_compute_props", ShaderKind::Compute);
                     if (props == nullptr) { return; }
                     if (num_threads_x == 0u || num_threads_y == 0u || num_threads_z == 0u) {
                         _impl->error("Builder::set_compute_props: [numthreads] must be non-zero");
                         return;
                     }
                     auto total = static_cast<uint64_t>(num_threads_x) *
                                  static_cast<uint64_t>(num_threads_y) *
                                  static_cast<uint64_t>(num_threads_z);
                     if (total > 1024ull) {
                         _impl->error(luisa::format("Builder::set_compute_props: [numthreads({}, {}, {})] "
                                                    "exceeds the 1024 thread limit",
                                                    num_threads_x, num_threads_y, num_threads_z));
                         return;
                     }
                     props->numThreads[0] = num_threads_x;
                     props->numThreads[1] = num_threads_y;
                     props->numThreads[2] = num_threads_z;
                     if (wave_size.has_value()) {
                         const auto &ws = wave_size.value();
                         if (!ws.is_valid()) {
                             _impl->error("Builder::set_compute_props: invalid wave size specification");
                             return;
                         }
                         if (ws.lane_count == 0u && ws.max_lanes > ws.min_lanes) {
                             if (!_impl->model.at_least(6u, 8u)) {
                                 _impl->error("Builder::set_compute_props: a ranged wave size requires "
                                              "shader model 6.8 or higher");
                                 return;
                             }
                             if (_impl->validator_minor < 8u) {
                                 _impl->error("Builder::set_compute_props: a ranged wave size requires "
                                              "DXIL validator version 1.8 or higher");
                                 return;
                             }
                         }
                         if (ws.lane_count != 0u) {
                             props->WaveSize = hlsl::DxilWaveSize::Translate(ws.lane_count);
                         } else {
                             props->WaveSize = hlsl::DxilWaveSize::Translate(
                                 ws.min_lanes, ws.max_lanes, ws.preferred_lanes);
                         }
                         if (!props->WaveSize.IsDefined()) {
                             props->WaveSize = hlsl::DxilWaveSize{};
                         }
                     } else {
                         props->WaveSize = hlsl::DxilWaveSize{};
                     }
                     _impl->commit_non_library_props();
                 });
}

void Builder::set_pixel_props(const PixelShaderProps &props) noexcept {
    guarded_call(_impl->diagnostics, "Builder::set_pixel_props", [this, &props] {
        auto *stage = _impl->stage_non_library_props("Builder::set_pixel_props", ShaderKind::Pixel);
        if (stage == nullptr) { return; }
        stage->ShaderProps.PS.EarlyDepthStencil = props.early_depth_stencil;
        _impl->commit_non_library_props();
    });
}

void Builder::set_geometry_props(const GeometryShaderProps &props) noexcept {
    guarded_call(_impl->diagnostics, "Builder::set_geometry_props", [this, &props] {
        auto *stage = _impl->stage_non_library_props("Builder::set_geometry_props", ShaderKind::Geometry);
        if (stage == nullptr) { return; }
        auto &gs = stage->ShaderProps.GS;
        gs.inputPrimitive = dxil_input_primitive(props.input_primitive);
        gs.maxVertexCount = props.max_vertex_count;
        gs.instanceCount = props.instance_count == 0u ? 1u : props.instance_count;
        for (auto i = 0u; i < hlsl::DXIL::kNumOutputStreams; i++) {
            gs.streamPrimitiveTopologies[i] =
                dxil_primitive_topology(props.stream_primitive_topologies[i]);
        }
        if (props.max_vertex_count == 0u) {
            _impl->error("Builder::set_geometry_props: [maxvertexcount] must be non-zero");
            return;
        }
        _impl->commit_non_library_props();
    });
}

void Builder::set_hull_props(const HullShaderProps &props, FunctionId patch_constant_fn) noexcept {
    guarded_call(_impl->diagnostics, "Builder::set_hull_props", [this, &props, patch_constant_fn] {
        auto *stage = _impl->stage_non_library_props("Builder::set_hull_props", ShaderKind::Hull);
        if (stage == nullptr) { return; }
        auto *patch_fn = _impl->function(patch_constant_fn);
        if (patch_fn == nullptr) {
            _impl->error("Builder::set_hull_props: invalid patch constant function handle");
            return;
        }
        if (patch_fn->empty()) {
            _impl->error("Builder::set_hull_props: the patch constant function must be a definition");
            return;
        }
        auto &hs = stage->ShaderProps.HS;
        hs.patchConstantFunc = patch_fn;
        hs.domain = dxil_tessellator_domain(props.domain);
        hs.partition = dxil_tessellator_partitioning(props.partition);
        hs.outputPrimitive = dxil_tessellator_output_primitive(props.output_primitive);
        hs.inputControlPoints = props.input_control_points;
        hs.outputControlPoints = props.output_control_points;
        hs.maxTessFactor = props.max_tess_factor;
        // Keep DxilModule::m_PatchConstantFunctions in sync (it drives
        // IsPatchConstantShader(), which the low-level passes query).
        const llvm::Function *key = nullptr;
        if (auto *entry = _impl->dxil->GetEntryFunction()) {
            if (_impl->dxil->HasDxilEntryProps(entry)) { key = entry; }
        }
        if (key == nullptr && !_impl->dxil->HasDxilEntryProps(nullptr)) { return; }
        _impl->dxil->SetPatchConstantFunctionForHS(const_cast<llvm::Function *>(key), patch_fn);
        patch_fn->setLinkage(llvm::GlobalValue::ExternalLinkage);
        patch_fn->addFnAttr(llvm::Attribute::NoUnwind);
        _impl->commit_non_library_props();
    });
}

void Builder::set_domain_props(const DomainShaderProps &props) noexcept {
    guarded_call(_impl->diagnostics, "Builder::set_domain_props", [this, &props] {
        auto *stage = _impl->stage_non_library_props("Builder::set_domain_props", ShaderKind::Domain);
        if (stage == nullptr) { return; }
        auto &ds = stage->ShaderProps.DS;
        ds.domain = dxil_tessellator_domain(props.domain);
        ds.inputControlPoints = props.input_control_points;
        _impl->commit_non_library_props();
    });
}

void Builder::set_mesh_props(const MeshShaderProps &props) noexcept {
    guarded_call(_impl->diagnostics, "Builder::set_mesh_props", [this, &props] {
        auto *stage = _impl->stage_non_library_props("Builder::set_mesh_props", ShaderKind::Mesh);
        if (stage == nullptr) { return; }
        auto &ms = stage->ShaderProps.MS;
        ms.maxVertexCount = props.max_vertex_count;
        ms.maxPrimitiveCount = props.max_primitive_count;
        ms.outputTopology = dxil_mesh_topology(props.output_topology);
        ms.payloadSizeInBytes = props.payload_size_in_bytes;
        stage->numThreads[0] = props.num_threads.x;
        stage->numThreads[1] = props.num_threads.y;
        stage->numThreads[2] = props.num_threads.z;
        _impl->commit_non_library_props();
    });
}

void Builder::set_amplification_props(const AmplificationShaderProps &props) noexcept {
    guarded_call(_impl->diagnostics, "Builder::set_amplification_props", [this, &props] {
        auto *stage = _impl->stage_non_library_props("Builder::set_amplification_props",
                                                    ShaderKind::Amplification);
        if (stage == nullptr) { return; }
        auto &as = stage->ShaderProps.AS;
        as.payloadSizeInBytes = props.payload_size_in_bytes;
        stage->numThreads[0] = props.num_threads.x;
        stage->numThreads[1] = props.num_threads.y;
        stage->numThreads[2] = props.num_threads.z;
        _impl->commit_non_library_props();
    });
}

void Builder::set_ray_tracing_entry_props(FunctionId fn, const RayTracingProps &props) noexcept {
    guarded_call(_impl->diagnostics, "Builder::set_ray_tracing_entry_props", [this, fn, &props] {
        if (!_impl->require_module("Builder::set_ray_tracing_entry_props")) { return; }
        if (!_impl->is_library()) {
            _impl->error("Builder::set_ray_tracing_entry_props: ray tracing entry points require a "
                         "library profile (lib_6_3 and later)");
            return;
        }
        auto *function = _impl->function(fn);
        if (function == nullptr) {
            _impl->error("Builder::set_ray_tracing_entry_props: invalid function handle");
            return;
        }
        if (function->empty()) {
            _impl->error("Builder::set_ray_tracing_entry_props: the entry point must be a definition");
            return;
        }
        auto kind = static_cast<hlsl::DXIL::ShaderKind>(static_cast<uint32_t>(props.kind));
        if (kind < hlsl::DXIL::ShaderKind::RayGeneration ||
            kind > hlsl::DXIL::ShaderKind::Callable) {
            _impl->error("Builder::set_ray_tracing_entry_props: invalid ray tracing shader kind");
            return;
        }
        hlsl::DxilFunctionProps staged;
        staged.shaderKind = kind;
        staged.ShaderProps.Ray.payloadSizeInBytes = props.payload_size;
        staged.ShaderProps.Ray.attributeSizeInBytes = props.attribute_size;
        if (kind == hlsl::DXIL::ShaderKind::Intersection && props.attribute_size == 0u) {
            _impl->warning("Builder::set_ray_tracing_entry_props: intersection shaders usually declare "
                           "a non-zero attribute size");
        }
        function->setLinkage(llvm::GlobalValue::ExternalLinkage);
        function->addFnAttr(llvm::Attribute::NoUnwind);
        auto *existing = _impl->find_library_entry(function);
        if (existing != nullptr) {
            // Updating an already registered entry keeps the property map (and
            // therefore every accumulated signature element) untouched.
            existing->props = staged;
            if (_impl->dxil->HasDxilEntryProps(function)) {
                _impl->dxil->GetDxilFunctionProps(function) = staged;
            }
        } else {
            Impl::LibraryEntry entry;
            entry.function = function;
            entry.props = staged;
            _impl->library_entries.push_back(std::move(entry));
            _impl->rebuild_library_entry_props("Builder::set_ray_tracing_entry_props");
        }
        _impl->library_signature_target = function;
    });
}

void Builder::add_subobject(const SubobjectDesc &subobject) noexcept {
    guarded_call(_impl->diagnostics, "Builder::add_subobject", [this, &subobject] {
        if (!_impl->require_module("Builder::add_subobject")) { return; }
        auto *dm = _impl->dxil;
        if (!_impl->is_library()) {
            _impl->error("Builder::add_subobject: DXR subobjects require a library profile");
            return;
        }
        auto name = std_string(subobject.name);
        if (name.empty()) {
            _impl->error("Builder::add_subobject: every subobject needs a name");
            return;
        }
        if (dm->GetSubobjects() == nullptr) {
            dm->ResetSubobjects(new hlsl::DxilSubobjects());
        }
        if (dm->GetSubobjects()->FindSubobject(name) != nullptr) {
            _impl->error(luisa::format("Builder::add_subobject: duplicate subobject '{}'", name.c_str()));
            return;
        }
        switch (subobject.kind) {
            case SubobjectKind::StateObjectConfig:
                dm->GetSubobjects()->CreateStateObjectConfig(
                    name, static_cast<uint32_t>(subobject.state_object_flags));
                break;
            case SubobjectKind::GlobalRootSignature:
            case SubobjectKind::LocalRootSignature: {
                if (subobject.root_signature.empty()) {
                    _impl->error("Builder::add_subobject: root signature subobjects need serialized bytes");
                    return;
                }
                auto *data = static_cast<const void *>(subobject.root_signature.data());
                auto size = static_cast<uint32_t>(subobject.root_signature.size());
                if (subobject.root_signature_text.empty()) {
                    dm->GetSubobjects()->CreateRootSignature(
                        name, subobject.kind == SubobjectKind::LocalRootSignature,
                        data, size);
                } else {
                    auto text = std_string(subobject.root_signature_text);
                    llvm::StringRef text_ref{text};
                    dm->GetSubobjects()->CreateRootSignature(
                        name, subobject.kind == SubobjectKind::LocalRootSignature,
                        data, size, &text_ref);
                }
                break;
            }
            case SubobjectKind::SubobjectToExportsAssociation: {
                std::vector<llvm::StringRef> exports;
                exports.reserve(subobject.exports.size());
                for (const auto &e : subobject.exports) {
                    exports.emplace_back(llvm::StringRef{e.data(), e.size()});
                }
                if (exports.empty()) {
                    _impl->error("Builder::add_subobject: export associations need at least one export");
                    return;
                }
                dm->GetSubobjects()->CreateSubobjectToExportsAssociation(
                    name, string_ref(subobject.associated_subobject),
                    exports.data(), static_cast<uint32_t>(exports.size()));
                break;
            }
            case SubobjectKind::RaytracingShaderConfig:
                dm->GetSubobjects()->CreateRaytracingShaderConfig(
                    name, subobject.max_payload_size, subobject.max_attribute_size);
                break;
            case SubobjectKind::RaytracingPipelineConfig:
                dm->GetSubobjects()->CreateRaytracingPipelineConfig(
                    name, subobject.max_trace_recursion_depth);
                break;
            case SubobjectKind::RaytracingPipelineConfig1:
                dm->GetSubobjects()->CreateRaytracingPipelineConfig1(
                    name, subobject.max_trace_recursion_depth,
                    static_cast<uint32_t>(subobject.pipeline_flags));
                break;
            case SubobjectKind::HitGroup:
                dm->GetSubobjects()->CreateHitGroup(
                    name, static_cast<hlsl::DXIL::HitGroupType>(
                              static_cast<uint32_t>(subobject.hit_group_type)),
                    string_ref(subobject.any_hit), string_ref(subobject.closest_hit),
                    string_ref(subobject.intersection));
                break;
            default:
                _impl->error("Builder::add_subobject: unsupported subobject kind");
                break;
        }
    });
}

// ===========================================================================
// 4.2 Type constructors
// ===========================================================================

TypeId Builder::make_void_type() noexcept {
    return guarded_value<TypeId>(_impl->diagnostics, "Builder::make_void_type", TypeId{}, [this] {
        return _impl->push_type(llvm::Type::getVoidTy(*_impl->context));
    });
}

TypeId Builder::make_bool_type() noexcept {
    return guarded_value<TypeId>(_impl->diagnostics, "Builder::make_bool_type", TypeId{}, [this] {
        return _impl->push_type(llvm::Type::getInt1Ty(*_impl->context));
    });
}

TypeId Builder::make_int_type(uint32_t bit_width) noexcept {
    return guarded_value<TypeId>(_impl->diagnostics, "Builder::make_int_type", TypeId{}, [this, bit_width] {
        switch (bit_width) {
            case 1u:
            case 8u:
            case 16u:
            case 32u:
            case 64u: break;
            default:
                _impl->error(luisa::format("Builder::make_int_type: unsupported width {}", bit_width));
                return TypeId{};
        }
        return _impl->push_type(llvm::Type::getIntNTy(*_impl->context, bit_width));
    });
}

TypeId Builder::make_float_type(uint32_t bit_width) noexcept {
    return guarded_value<TypeId>(_impl->diagnostics, "Builder::make_float_type", TypeId{}, [this, bit_width] {
        switch (bit_width) {
            case 16u: return _impl->push_type(llvm::Type::getHalfTy(*_impl->context));
            case 32u: return _impl->push_type(llvm::Type::getFloatTy(*_impl->context));
            case 64u: return _impl->push_type(llvm::Type::getDoubleTy(*_impl->context));
            default:
                _impl->error(luisa::format("Builder::make_float_type: unsupported width {}", bit_width));
                return TypeId{};
        }
    });
}

TypeId Builder::make_vector_type(TypeId elem, uint32_t count) noexcept {
    return guarded_value<TypeId>(_impl->diagnostics, "Builder::make_vector_type", TypeId{},
                                 [this, elem, count] {
                                     auto *element = _impl->type(elem);
                                     if (element == nullptr) {
                                         _impl->error("Builder::make_vector_type: invalid element type");
                                         return TypeId{};
                                     }
                                     if (count == 1u) { return elem; }
                                     if (count == 0u || count > 4u) {
                                         _impl->error(luisa::format("Builder::make_vector_type: unsupported "
                                                                    "element count {}",
                                                                    count));
                                         return TypeId{};
                                     }
                                     return _impl->push_type(llvm::VectorType::get(element, count));
                                 });
}

TypeId Builder::make_array_type(TypeId elem, uint64_t count) noexcept {
    return guarded_value<TypeId>(_impl->diagnostics, "Builder::make_array_type", TypeId{},
                                 [this, elem, count] {
                                     auto *element = _impl->type(elem);
                                     if (element == nullptr) {
                                         _impl->error("Builder::make_array_type: invalid element type");
                                         return TypeId{};
                                     }
                                     if (count == 0u) {
                                         _impl->error("Builder::make_array_type: array size must be non-zero");
                                         return TypeId{};
                                     }
                                     return _impl->push_type(llvm::ArrayType::get(element, count));
                                 });
}

TypeId Builder::make_pointer_type(TypeId pointee, AddressSpace addr_space) noexcept {
    return guarded_value<TypeId>(_impl->diagnostics, "Builder::make_pointer_type", TypeId{},
                                 [this, pointee, addr_space] {
                                     auto *element = _impl->type(pointee);
                                     if (element == nullptr) {
                                         _impl->error("Builder::make_pointer_type: invalid pointee type");
                                         return TypeId{};
                                     }
                                     auto space = static_cast<uint32_t>(addr_space);
                                     if (space > hlsl::DXIL::kImmediateCBufferAddrSpace) {
                                         _impl->error(luisa::format("Builder::make_pointer_type: "
                                                                    "unsupported address space {}",
                                                                    space));
                                         return TypeId{};
                                     }
                                     return _impl->push_type(llvm::PointerType::get(element, space));
                                 });
}

TypeId Builder::make_struct_type(luisa::span<const TypeId> members,
                                 luisa::string_view name, bool is_packed) noexcept {
    return guarded_value<TypeId>(_impl->diagnostics, "Builder::make_struct_type", TypeId{},
                                 [this, members, name, is_packed] {
                                     std::vector<llvm::Type *> element_types;
                                     element_types.reserve(members.size());
                                     for (auto member : members) {
                                         auto *element = _impl->type(member);
                                         if (element == nullptr) {
                                             _impl->error("Builder::make_struct_type: invalid member type");
                                             return TypeId{};
                                         }
                                         element_types.push_back(element);
                                     }
                                     if (name.empty()) {
                                         return _impl->push_type(llvm::StructType::get(
                                             *_impl->context, element_types, is_packed));
                                     }
                                     auto *existing = _impl->module->getTypeByName(string_ref(name));
                                     if (existing != nullptr) {
                                         if (!existing->isStructTy() ||
                                             existing->getStructNumElements() != element_types.size()) {
                                             _impl->error(luisa::format(
                                                 "Builder::make_struct_type: type name '{}' is already used",
                                                 terminated(name).c_str()));
                                             return TypeId{};
                                         }
                                         return _impl->push_type(existing);
                                     }
                                     auto *type = llvm::StructType::create(*_impl->context, element_types,
                                                                           string_ref(name), is_packed);
                                     return _impl->push_type(type);
                                 });
}

TypeId Builder::make_struct_type_with_annotations(luisa::span<const StructFieldDesc> fields,
                                                 luisa::string_view name) noexcept {
    return guarded_value<TypeId>(_impl->diagnostics, "Builder::make_struct_type_with_annotations",
                                 TypeId{}, [this, fields, name] {
                                     if (!_impl->require_module("Builder::make_struct_type_with_annotations")) {
                                         return TypeId{};
                                     }
                                     if (name.empty()) {
                                         _impl->error("Builder::make_struct_type_with_annotations: a type name "
                                                      "is required to carry DxilTypeSystem annotations");
                                         return TypeId{};
                                     }
                                     std::vector<llvm::Type *> element_types;
                                     element_types.reserve(fields.size());
                                     for (const auto &field : fields) {
                                         auto *element = _impl->type(field.type);
                                         if (element == nullptr) {
                                             _impl->error("Builder::make_struct_type_with_annotations: invalid "
                                                          "field type");
                                             return TypeId{};
                                         }
                                         element_types.push_back(element);
                                     }
                                     llvm::StructType *struct_type = nullptr;
                                     if (auto *existing = _impl->module->getTypeByName(string_ref(name))) {
                                         if (!existing->isStructTy() ||
                                             existing->getStructNumElements() != element_types.size()) {
                                             _impl->error(luisa::format(
                                                 "Builder::make_struct_type_with_annotations: type name '{}' is "
                                                 "already used",
                                                 terminated(name).c_str()));
                                             return TypeId{};
                                         }
                                         struct_type = llvm::cast<llvm::StructType>(existing);
                                     } else {
                                         struct_type = llvm::StructType::create(
                                             *_impl->context, element_types, string_ref(name), false);
                                     }
                                     auto &type_system = _impl->dxil->GetTypeSystem();
                                     if (type_system.GetStructAnnotation(struct_type) == nullptr) {
                                         auto *annotation = type_system.AddStructAnnotation(struct_type);
                                         uint32_t buffer_size = 0u;
                                         for (auto i = 0u; i < fields.size(); i++) {
                                             const auto &field = fields[i];
                                             auto &field_annotation = annotation->GetFieldAnnotation(i);
                                             if (field.comp_type != CompType::Invalid) {
                                                 field_annotation.SetCompType(dxil_comp_type(field.comp_type).GetKind());
                                             }
                                             field_annotation.SetCBufferOffset(field.offset_in_bytes);
                                             if (!field.name.empty()) {
                                                 field_annotation.SetFieldName(std_string(field.name));
                                             }
                                             if (field.cols > 1u) {
                                                 field_annotation.SetVectorSize(field.cols);
                                             }
                                             if (field.is_matrix) {
                                                 hlsl::DxilMatrixAnnotation matrix;
                                                 matrix.Rows = field.rows;
                                                 matrix.Cols = field.cols;
                                                 matrix.Orientation = field.is_row_major
                                                                          ? hlsl::MatrixOrientation::RowMajor
                                                                          : hlsl::MatrixOrientation::ColumnMajor;
                                                 field_annotation.SetMatrixAnnotation(matrix);
                                             }
                                             uint64_t element_bytes = 0u;
                                             if (field.is_matrix) {
                                                 element_bytes = static_cast<uint64_t>(field.matrix_stride_in_bytes) *
                                                                 std::max(field.rows, 1u);
                                             } else {
                                                 element_bytes = static_cast<uint64_t>(
                                                                     comp_type_bit_width(field.comp_type)) /
                                                                 8ull *
                                                                 std::max(field.rows, 1u) *
                                                                 std::max(field.cols, 1u);
                                             }
                                             auto end = static_cast<uint64_t>(field.offset_in_bytes) + element_bytes;
                                             buffer_size = std::max(buffer_size,
                                                                    static_cast<uint32_t>(std::min<uint64_t>(
                                                                        end, 0xFFFFFFFFull)));
                                         }
                                         annotation->SetCBufferSize(buffer_size);
                                         type_system.FinishStructAnnotation(*annotation);
                                     }
                                     return _impl->push_type(struct_type);
                                 });
}

TypeId Builder::make_function_type(TypeId ret_type, luisa::span<const TypeId> param_types) noexcept {
    return guarded_value<TypeId>(_impl->diagnostics, "Builder::make_function_type", TypeId{},
                                 [this, ret_type, param_types] {
                                     auto *ret = _impl->type(ret_type);
                                     if (ret == nullptr) {
                                         _impl->error("Builder::make_function_type: invalid return type");
                                         return TypeId{};
                                     }
                                     std::vector<llvm::Type *> params;
                                     params.reserve(param_types.size());
                                     for (auto param : param_types) {
                                         auto *element = _impl->type(param);
                                         if (element == nullptr) {
                                             _impl->error("Builder::make_function_type: invalid parameter type");
                                             return TypeId{};
                                         }
                                         params.push_back(element);
                                     }
                                     return _impl->push_type(llvm::FunctionType::get(ret, params, false));
                                 });
}

TypeId Builder::handle_type() noexcept {
    return guarded_value<TypeId>(_impl->diagnostics, "Builder::handle_type", TypeId{}, [this] {
        if (!_impl->require_module("Builder::handle_type")) { return TypeId{}; }
        return _impl->push_type(_impl->dxil->GetOP()->GetHandleType());
    });
}

TypeId Builder::resource_properties_type() noexcept {
    return guarded_value<TypeId>(_impl->diagnostics, "Builder::resource_properties_type", TypeId{}, [this] {
        if (!_impl->require_module("Builder::resource_properties_type")) { return TypeId{}; }
        if (!_impl->model.at_least(6u, 6u)) {
            _impl->error("Builder::resource_properties_type: %dx.types.ResourceProperties requires shader model 6.6+");
            return TypeId{};
        }
        return _impl->push_type(_impl->dxil->GetOP()->GetResourcePropertiesType());
    });
}

TypeId Builder::res_ret_type(TypeId elem_type) noexcept {
    return guarded_value<TypeId>(_impl->diagnostics, "Builder::res_ret_type", TypeId{}, [this, elem_type] {
        if (!_impl->require_module("Builder::res_ret_type")) { return TypeId{}; }
        auto *element = _impl->type(elem_type);
        if (element == nullptr) {
            _impl->error("Builder::res_ret_type: invalid element type");
            return TypeId{};
        }
        return _impl->push_type(_impl->dxil->GetOP()->GetResRetType(element));
    });
}

TypeId Builder::cbuf_ret_type(TypeId elem_type) noexcept {
    return guarded_value<TypeId>(_impl->diagnostics, "Builder::cbuf_ret_type", TypeId{}, [this, elem_type] {
        if (!_impl->require_module("Builder::cbuf_ret_type")) { return TypeId{}; }
        auto *element = _impl->type(elem_type);
        if (element == nullptr) {
            _impl->error("Builder::cbuf_ret_type: invalid element type");
            return TypeId{};
        }
        return _impl->push_type(_impl->dxil->GetOP()->GetCBufferRetType(element));
    });
}

TypeId Builder::dimensions_type() noexcept {
    return guarded_value<TypeId>(_impl->diagnostics, "Builder::dimensions_type", TypeId{}, [this] {
        if (!_impl->require_module("Builder::dimensions_type")) { return TypeId{}; }
        return _impl->push_type(_impl->dxil->GetOP()->GetDimensionsType());
    });
}

TypeId Builder::split_double_type() noexcept {
    return guarded_value<TypeId>(_impl->diagnostics, "Builder::split_double_type", TypeId{}, [this] {
        if (!_impl->require_module("Builder::split_double_type")) { return TypeId{}; }
        return _impl->push_type(_impl->dxil->GetOP()->GetSplitDoubleType());
    });
}// ===========================================================================
// 4.3 Constants & globals
// ===========================================================================

ValueId Builder::make_bool_constant(bool value) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::make_bool_constant", ValueId{},
                                  [this, value] {
                                      return _impl->push_value(llvm::ConstantInt::get(
                                          llvm::Type::getInt1Ty(*_impl->context), value ? 1u : 0u));
                                  });
}

ValueId Builder::make_int_constant(uint32_t bit_width, uint64_t value, bool is_signed) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::make_int_constant", ValueId{},
                                  [this, bit_width, value, is_signed] {
                                      switch (bit_width) {
                                          case 1u:
                                          case 8u:
                                          case 16u:
                                          case 32u:
                                          case 64u: break;
                                          default:
                                              _impl->error(luisa::format(
                                                  "Builder::make_int_constant: unsupported width {}",
                                                  bit_width));
                                              return ValueId{};
                                      }
                                      auto *type = llvm::Type::getIntNTy(*_impl->context, bit_width);
                                      return _impl->push_value(
                                          llvm::ConstantInt::get(type, value, is_signed));
                                  });
}

ValueId Builder::make_float16_constant(luisa::half value) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::make_float16_constant", ValueId{},
                                  [this, value] {
                                      static_assert(sizeof(luisa::half) == sizeof(uint16_t),
                                                    "luisa::half must be an IEEE-754 binary16 value");
                                      uint16_t bits = 0u;
                                      std::memcpy(&bits, &value, sizeof(bits));
                                      auto ap = llvm::APFloat{llvm::APFloat::IEEEhalf,
                                                              llvm::APInt{16u, bits}};
                                      return _impl->push_value(
                                          llvm::ConstantFP::get(*_impl->context, ap));
                                  });
}

ValueId Builder::make_float16_bits_constant(uint16_t ieee754_bits) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::make_float16_bits_constant", ValueId{},
                                  [this, ieee754_bits] {
                                      auto ap = llvm::APFloat{llvm::APFloat::IEEEhalf,
                                                              llvm::APInt{16u, ieee754_bits}};
                                      return _impl->push_value(
                                          llvm::ConstantFP::get(*_impl->context, ap));
                                  });
}

ValueId Builder::make_float_constant(float value) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::make_float_constant", ValueId{},
                                  [this, value] {
                                      // Reinterpret the host bits instead of letting
                                      // APFloat(float) widen the value: the widening
                                      // path may canonicalize NaN payloads and is an
                                      // extra (inexact) host FPU round trip.
                                      static_assert(sizeof(float) == sizeof(uint32_t),
                                                    "float must be an IEEE-754 binary32 value");
                                      uint32_t bits = 0u;
                                      std::memcpy(&bits, &value, sizeof(bits));
                                      auto ap = llvm::APFloat{llvm::APFloat::IEEEsingle,
                                                              llvm::APInt{32u, bits}};
                                      return _impl->push_value(
                                          llvm::ConstantFP::get(*_impl->context, ap));
                                  });
}

ValueId Builder::make_double_constant(double value) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::make_double_constant", ValueId{},
                                  [this, value] {
                                      // See make_float_constant: memcpy keeps the exact
                                      // IEEE-754 encoding of -0.0 and of NaN payloads.
                                      static_assert(sizeof(double) == sizeof(uint64_t),
                                                    "double must be an IEEE-754 binary64 value");
                                      uint64_t bits = 0u;
                                      std::memcpy(&bits, &value, sizeof(bits));
                                      auto ap = llvm::APFloat{llvm::APFloat::IEEEdouble,
                                                              llvm::APInt{64u, bits}};
                                      return _impl->push_value(
                                          llvm::ConstantFP::get(*_impl->context, ap));
                                  });
}

ValueId Builder::make_float32_bits_constant(uint32_t ieee754_bits) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::make_float32_bits_constant", ValueId{},
                                  [this, ieee754_bits] {
                                      auto ap = llvm::APFloat{llvm::APFloat::IEEEsingle,
                                                              llvm::APInt{32u, ieee754_bits}};
                                      return _impl->push_value(
                                          llvm::ConstantFP::get(*_impl->context, ap));
                                  });
}

ValueId Builder::make_float64_bits_constant(uint64_t ieee754_bits) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::make_float64_bits_constant", ValueId{},
                                  [this, ieee754_bits] {
                                      auto ap = llvm::APFloat{llvm::APFloat::IEEEdouble,
                                                              llvm::APInt{64u, ieee754_bits}};
                                      return _impl->push_value(
                                          llvm::ConstantFP::get(*_impl->context, ap));
                                  });
}

ValueId Builder::make_undef(TypeId type) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::make_undef", ValueId{}, [this, type] {
        auto *ty = _impl->type(type);
        if (ty == nullptr) {
            _impl->error("Builder::make_undef: invalid type handle");
            return ValueId{};
        }
        if (ty->isVoidTy()) {
            _impl->error("Builder::make_undef: cannot build an undef value of void type");
            return ValueId{};
        }
        return _impl->push_value(llvm::UndefValue::get(ty));
    });
}

ValueId Builder::make_null_constant(TypeId type) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::make_null_constant", ValueId{},
                                  [this, type] {
                                      auto *ty = _impl->type(type);
                                      if (ty == nullptr) {
                                          _impl->error("Builder::make_null_constant: invalid type handle");
                                          return ValueId{};
                                      }
                                      if (ty->isVoidTy() || !ty->isSized()) {
                                          _impl->error("Builder::make_null_constant: unsized type");
                                          return ValueId{};
                                      }
                                      return _impl->push_value(llvm::Constant::getNullValue(ty));
                                  });
}

ValueId Builder::make_struct_constant(TypeId struct_type,
                                      luisa::span<const ValueId> elements) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::make_struct_constant", ValueId{},
                                  [this, struct_type, elements] {
                                      auto *ty = _impl->type(struct_type);
                                      if (ty == nullptr || !ty->isStructTy()) {
                                          _impl->error("Builder::make_struct_constant: invalid struct type");
                                          return ValueId{};
                                      }
                                      auto *st = llvm::cast<llvm::StructType>(ty);
                                      if (st->getNumElements() != elements.size()) {
                                          _impl->error(luisa::format(
                                              "Builder::make_struct_constant: expected {} field(s), got {}",
                                              st->getNumElements(), elements.size()));
                                          return ValueId{};
                                      }
                                      std::vector<llvm::Constant *> values;
                                      values.reserve(elements.size());
                                      for (size_t i = 0u; i < elements.size(); i++) {
                                          auto *element = _impl->value(elements[i]);
                                          if (element == nullptr) {
                                              values.push_back(llvm::UndefValue::get(
                                                  st->getElementType(static_cast<unsigned>(i))));
                                              continue;
                                          }
                                          auto *constant = llvm::dyn_cast<llvm::Constant>(element);
                                          if (constant == nullptr ||
                                              constant->getType() != st->getElementType(
                                                                        static_cast<unsigned>(i))) {
                                              _impl->error(luisa::format(
                                                  "Builder::make_struct_constant: field {} is not a matching "
                                                  "constant",
                                                  i));
                                              return ValueId{};
                                          }
                                          values.push_back(constant);
                                      }
                                      return _impl->push_value(llvm::ConstantStruct::get(st, values));
                                  });
}

ValueId Builder::make_array_constant(TypeId array_type,
                                     luisa::span<const ValueId> elements) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::make_array_constant", ValueId{},
                                  [this, array_type, elements] {
                                      auto *ty = _impl->type(array_type);
                                      if (ty == nullptr || !ty->isArrayTy()) {
                                          _impl->error("Builder::make_array_constant: invalid array type");
                                          return ValueId{};
                                      }
                                      auto *at = llvm::cast<llvm::ArrayType>(ty);
                                      if (at->getNumElements() != elements.size()) {
                                          _impl->error(luisa::format(
                                              "Builder::make_array_constant: expected {} element(s), got {}",
                                              at->getNumElements(), elements.size()));
                                          return ValueId{};
                                      }
                                      std::vector<llvm::Constant *> values;
                                      values.reserve(elements.size());
                                      for (auto element : elements) {
                                          auto *constant = llvm::dyn_cast_or_null<llvm::Constant>(
                                              _impl->value(element));
                                          if (constant == nullptr ||
                                              constant->getType() != at->getElementType()) {
                                              _impl->error("Builder::make_array_constant: element is not a "
                                                           "matching constant");
                                              return ValueId{};
                                          }
                                          values.push_back(constant);
                                      }
                                      return _impl->push_value(llvm::ConstantArray::get(at, values));
                                  });
}

ValueId Builder::make_vector_constant(luisa::span<const ValueId> elements) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::make_vector_constant", ValueId{},
                                  [this, elements] {
                                      if (elements.empty()) {
                                          _impl->error("Builder::make_vector_constant: empty element list");
                                          return ValueId{};
                                      }
                                      std::vector<llvm::Constant *> values;
                                      values.reserve(elements.size());
                                      for (auto element : elements) {
                                          auto *constant = llvm::dyn_cast_or_null<llvm::Constant>(
                                              _impl->value(element));
                                          if (constant == nullptr) {
                                              _impl->error("Builder::make_vector_constant: element is not a "
                                                           "constant");
                                              return ValueId{};
                                          }
                                          values.push_back(constant);
                                      }
                                      for (size_t i = 1u; i < values.size(); i++) {
                                          if (values[i]->getType() != values[0]->getType()) {
                                              _impl->error("Builder::make_vector_constant: mismatched element "
                                                           "types");
                                              return ValueId{};
                                          }
                                      }
                                      return _impl->push_value(llvm::ConstantVector::get(values));
                                  });
}

ValueId Builder::add_group_shared_global(TypeId type, luisa::string_view name,
                                         uint32_t align) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::add_group_shared_global", ValueId{},
                                  [this, type, name, align] {
                                      if (!_impl->require_module("Builder::add_group_shared_global")) {
                                          return ValueId{};
                                      }
                                      auto *ty = _impl->type(type);
                                      if (ty == nullptr || ty->isVoidTy() || !ty->isSized()) {
                                          _impl->error("Builder::add_group_shared_global: invalid type");
                                          return ValueId{};
                                      }
                                      if (_impl->module->getGlobalVariable(string_ref(name)) != nullptr) {
                                          _impl->error(luisa::format(
                                              "Builder::add_group_shared_global: the global '{}' already exists",
                                              terminated(name).c_str()));
                                          return ValueId{};
                                      }
                                      // Groupshared memory lives in address space 3 and is
                                      // internal to the shader.
                                      auto *global = new llvm::GlobalVariable(
                                          *_impl->module, ty, /*isConstant=*/false,
                                          llvm::GlobalValue::InternalLinkage,
                                          llvm::Constant::getNullValue(ty), string_ref(name), nullptr,
                                          llvm::GlobalVariable::NotThreadLocal,
                                          hlsl::DXIL::kTGSMAddrSpace);
                                      if (align > 1u && (align & (align - 1u)) == 0u) {
                                          global->setAlignment(align);
                                      }
                                      // `llvm.used` keeps the symbol alive and satisfies the
                                      // validator rule that internal globals must have a user.
                                      _impl->dxil->GetLLVMUsed().push_back(global);
                                      return _impl->push_value(global);
                                  });
}

ValueId Builder::add_static_global(TypeId type, luisa::string_view name, ValueId initializer,
                                   bool is_constant, uint32_t align) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::add_static_global", ValueId{},
                                  [this, type, name, initializer, is_constant, align] {
                                      if (!_impl->require_module("Builder::add_static_global")) {
                                          return ValueId{};
                                      }
                                      auto *ty = _impl->type(type);
                                      if (ty == nullptr || ty->isVoidTy() || !ty->isSized()) {
                                          _impl->error("Builder::add_static_global: invalid type");
                                          return ValueId{};
                                      }
                                      if (_impl->module->getGlobalVariable(string_ref(name)) != nullptr) {
                                          _impl->error(luisa::format(
                                              "Builder::add_static_global: the global '{}' already exists",
                                              terminated(name).c_str()));
                                          return ValueId{};
                                      }
                                      llvm::Constant *initial_value = nullptr;
                                      if (static_cast<bool>(initializer)) {
                                          auto *init = llvm::dyn_cast_or_null<llvm::Constant>(
                                              _impl->value(initializer));
                                          if (init == nullptr || init->getType() != ty) {
                                              _impl->error("Builder::add_static_global: the initializer is not "
                                                           "a matching constant");
                                              return ValueId{};
                                          }
                                          initial_value = init;
                                      } else {
                                          initial_value = llvm::Constant::getNullValue(ty);
                                      }
                                      auto *global = new llvm::GlobalVariable(
                                          *_impl->module, ty, is_constant,
                                          llvm::GlobalValue::InternalLinkage, initial_value,
                                          string_ref(name), nullptr,
                                          llvm::GlobalVariable::NotThreadLocal,
                                          hlsl::DXIL::kDefaultAddrSpace);
                                      if (align > 1u && (align & (align - 1u)) == 0u) {
                                          global->setAlignment(align);
                                      }
                                      _impl->dxil->GetLLVMUsed().push_back(global);
                                      return _impl->push_value(global);
                                  });
}

// ===========================================================================
// 4.4 Resources
// ===========================================================================

namespace {

//! Element/return type stored inside a resource object struct: textures and
//! typed buffers use a 4-component vector of the component type, structured
//! buffers store the element struct, raw buffers store an i32.
[[nodiscard]] llvm::Type *resource_object_element_type(llvm::LLVMContext &ctx,
                                                       ResourceKind kind,
                                                       CompType comp_type,
                                                       llvm::Type *user_element) noexcept {
    switch (kind) {
        case ResourceKind::StructuredBuffer:
        case ResourceKind::TBuffer:
            return user_element;// required by the caller
        case ResourceKind::TypedBuffer: {
            // `RWBuffer<T>` stores a single T, so the resource object element type
            // is the scalar component type rather than a 4-component vector.
            if (user_element != nullptr) { return user_element; }
            return dxil_comp_type(comp_type).GetLLVMType(ctx);
        }
        case ResourceKind::RawBuffer:
        case ResourceKind::RTAccelerationStructure:
        case ResourceKind::FeedbackTexture2D:
        case ResourceKind::FeedbackTexture2DArray:
        case ResourceKind::CBuffer:
        case ResourceKind::Sampler:
        case ResourceKind::Invalid:
        case ResourceKind::NumEntries:
            return llvm::Type::getInt32Ty(ctx);
        default:
            break;
    }
    auto *component = dxil_comp_type(comp_type).GetLLVMType(ctx);
    if (component == nullptr) { return nullptr; }
    return llvm::VectorType::get(component, 4u);
}

//! Creates (or reuses) the named struct type that represents the HLSL resource
//! object, e.g. `%"class.MyBuffer" = type { %struct.Element }`.
[[nodiscard]] llvm::StructType *get_or_create_resource_object_type(llvm::Module &module,
                                                                  luisa::string_view name,
                                                                  llvm::Type *element) noexcept {
    auto type_name = luisa::string{"class."};
    type_name.append(name.data(), name.size());
    auto ref = string_ref(type_name);
    if (auto *existing = module.getTypeByName(ref)) {
        return existing->isStructTy() ? llvm::cast<llvm::StructType>(existing) : nullptr;
    }
    std::vector<llvm::Type *> fields{element};
    return llvm::StructType::create(module.getContext(), fields, ref, false);
}

}// namespace

ResourceId Builder::add_cbuffer(const CBufferDesc &desc) noexcept {
    return guarded_value<ResourceId>(_impl->diagnostics, "Builder::add_cbuffer", ResourceId{},
                                     [this, &desc] {
                                         if (!_impl->require_module("Builder::add_cbuffer")) {
                                             return ResourceId{};
                                         }
                                         if (desc.name.empty()) {
                                             _impl->error("Builder::add_cbuffer: a resource name is required");
                                             return ResourceId{};
                                         }
                                         if (desc.range_size == 0u) {
                                             _impl->error("Builder::add_cbuffer: range size must be non-zero");
                                             return ResourceId{};
                                         }
                                         auto *struct_type = _impl->type(desc.struct_type);
                                         if (struct_type == nullptr || !struct_type->isStructTy()) {
                                             _impl->error("Builder::add_cbuffer: the buffer type must be a "
                                                          "struct type");
                                             return ResourceId{};
                                         }
                                         if (!llvm::cast<llvm::StructType>(struct_type)->hasName()) {
                                             // DxilTypeSystem and the reflection writers identify cbuffer
                                             // layouts by name; an anonymous struct type is renamed once.
                                             auto type_name = luisa::string{"struct."};
                                             type_name.append(desc.name.data(), desc.name.size());
                                             llvm::cast<llvm::StructType>(struct_type)->setName(
                                                 string_ref(type_name));
                                         }
                                         auto *dm = _impl->dxil;
                                         uint32_t count = desc.range_size == UINT32_MAX ? 1u : desc.range_size;
                                         llvm::Type *symbol_type = struct_type;
                                         if (count > 1u) {
                                             symbol_type = llvm::ArrayType::get(struct_type, count);
                                         }
                                         auto *global = new llvm::GlobalVariable(
                                             *_impl->module, symbol_type, /*isConstant=*/false,
                                             llvm::GlobalValue::ExternalLinkage,
                                             /*Initializer=*/nullptr, string_ref(desc.name), nullptr,
                                             llvm::GlobalVariable::NotThreadLocal,
                                             hlsl::DXIL::kDefaultAddrSpace);
                                         // Allocated with the global operator new: hlsl::DxilModule stores it in a
        // std::unique_ptr, which must release it through the same heap.
        auto resource = std::make_unique<hlsl::DxilCBuffer>();
                                         resource->SetKind(hlsl::DXIL::ResourceKind::CBuffer);
                                         resource->SetGlobalName(std_string(desc.name));
                                         resource->SetGlobalSymbol(global);
                                         resource->SetHLSLType(global->getType());
                                         resource->SetLowerBound(desc.reg_slot);
                                         resource->SetRangeSize(desc.range_size);
                                         resource->SetSpaceID(desc.reg_space);
                                         resource->SetSize(desc.size_in_bytes);
                                         auto index = static_cast<uint32_t>(dm->GetCBuffers().size());
                                         resource->SetID(index);
                                         dm->AddCBuffer(std::unique_ptr<hlsl::DxilCBuffer>{resource.release()});
                                         dm->GetLLVMUsed().push_back(global);
                                         // A cbuffer annotation is optional for validation, but keeping the
                                         // buffer size in DxilTypeSystem lets the validator verify the layout.
                                         auto &type_system = dm->GetTypeSystem();
                                         if (auto *annotation = type_system.GetStructAnnotation(
                                                 llvm::cast<llvm::StructType>(struct_type))) {
                                             if (annotation->GetCBufferSize() == 0u &&
                                                 desc.size_in_bytes != 0u) {
                                                 annotation->SetCBufferSize(desc.size_in_bytes);
                                                 type_system.FinishStructAnnotation(*annotation);
                                             }
                                         }
                                         Impl::ResourceEntry entry;
                                         entry.res_class = ResourceClass::CBuffer;
                                         entry.index = index;
                                         entry.global = global;
                                         entry.element_type = struct_type;
                                         entry.range_size = desc.range_size;
                                         _impl->resources.push_back(entry);
                                         return ResourceId{static_cast<uint32_t>(_impl->resources.size())};
                                     });
}

ResourceId Builder::add_srv(const SRVDesc &desc) noexcept {
    return guarded_value<ResourceId>(_impl->diagnostics, "Builder::add_srv", ResourceId{},
                                     [this, &desc] {
                                         if (!_impl->require_module("Builder::add_srv")) {
                                             return ResourceId{};
                                         }
                                         if (desc.name.empty()) {
                                             _impl->error("Builder::add_srv: a resource name is required");
                                             return ResourceId{};
                                         }
                                         if (desc.kind == ResourceKind::Invalid) {
                                             _impl->error("Builder::add_srv: a resource kind is required");
                                             return ResourceId{};
                                         }
                                         if (desc.range_size == 0u) {
                                             _impl->error("Builder::add_srv: range size must be non-zero");
                                             return ResourceId{};
                                         }
                                         if (desc.kind == ResourceKind::CBuffer ||
                                             desc.kind == ResourceKind::Sampler ||
                                             desc.kind == ResourceKind::FeedbackTexture2D ||
                                             desc.kind == ResourceKind::FeedbackTexture2DArray) {
                                             _impl->error("Builder::add_srv: the resource kind cannot be used as "
                                                          "an SRV");
                                             return ResourceId{};
                                         }
                                         auto *user_element = desc.struct_type_or_elem_type
                                                                  ? _impl->type(desc.struct_type_or_elem_type)
                                                                  : nullptr;
                                         if ((desc.kind == ResourceKind::StructuredBuffer ||
                                              desc.kind == ResourceKind::TBuffer) &&
                                             user_element == nullptr) {
                                             _impl->error("Builder::add_srv: structured buffers and tbuffers need "
                                                          "an element type");
                                             return ResourceId{};
                                         }
                                         auto *element = resource_object_element_type(
                                             *_impl->context, desc.kind, desc.comp_type, user_element);
                                         if (element == nullptr) {
                                             _impl->error("Builder::add_srv: invalid component type");
                                             return ResourceId{};
                                         }
                                         auto *object_type = get_or_create_resource_object_type(
                                             *_impl->module, view_of(desc.name), element);
                                         if (object_type == nullptr) {
                                             _impl->error(luisa::format(
                                                 "Builder::add_srv: the type name of resource '{}' is already "
                                                 "taken",
                                                 terminated(desc.name).c_str()));
                                             return ResourceId{};
                                         }
                                         auto *dm = _impl->dxil;
                                         uint32_t count = desc.range_size == UINT32_MAX ? 1u : desc.range_size;
                                         llvm::Type *symbol_type = object_type;
                                         if (count > 1u) {
                                             symbol_type = llvm::ArrayType::get(object_type, count);
                                         }
                                         auto *global = new llvm::GlobalVariable(
                                             *_impl->module, symbol_type, /*isConstant=*/false,
                                             llvm::GlobalValue::ExternalLinkage,
                                             /*Initializer=*/nullptr, string_ref(desc.name), nullptr,
                                             llvm::GlobalVariable::NotThreadLocal,
                                             hlsl::DXIL::kDefaultAddrSpace);
                                         // Allocated with the global operator new: hlsl::DxilModule stores it in a
        // std::unique_ptr, which must release it through the same heap.
        auto resource = std::make_unique<hlsl::DxilResource>();
                                         resource->SetRW(false);// SRV class
                                         resource->SetKind(dxil_resource_kind(desc.kind));
                                         resource->SetCompType(dxil_comp_type(desc.comp_type));
                                         resource->SetSampleCount(desc.sample_count);
                                         resource->SetElementStride(
                                             desc.kind == ResourceKind::RawBuffer
                                                 ? 1u
                                                 : (desc.kind == ResourceKind::StructuredBuffer
                                                        ? (desc.struct_stride == 0u ? 4u : desc.struct_stride)
                                                        : 4u));
                                         resource->SetGlobalName(std_string(desc.name));
                                         resource->SetGlobalSymbol(global);
                                         resource->SetHLSLType(global->getType());
                                         resource->SetLowerBound(desc.reg_slot);
                                         resource->SetRangeSize(desc.range_size);
                                         resource->SetSpaceID(desc.reg_space);
                                         auto index = static_cast<uint32_t>(dm->GetSRVs().size());
                                         resource->SetID(index);
                                         dm->AddSRV(std::unique_ptr<hlsl::DxilResource>{resource.release()});
                                         dm->GetLLVMUsed().push_back(global);
                                         Impl::ResourceEntry entry;
                                         entry.res_class = ResourceClass::SRV;
                                         entry.index = index;
                                         entry.global = global;
                                         entry.element_type = object_type;
                                         entry.range_size = desc.range_size;
                                         _impl->resources.push_back(entry);
                                         return ResourceId{static_cast<uint32_t>(_impl->resources.size())};
                                     });
}

ResourceId Builder::add_uav(const UAVDesc &desc) noexcept {
    return guarded_value<ResourceId>(_impl->diagnostics, "Builder::add_uav", ResourceId{},
                                     [this, &desc] {
                                         if (!_impl->require_module("Builder::add_uav")) {
                                             return ResourceId{};
                                         }
                                         if (desc.name.empty()) {
                                             _impl->error("Builder::add_uav: a resource name is required");
                                             return ResourceId{};
                                         }
                                         if (desc.kind == ResourceKind::Invalid) {
                                             _impl->error("Builder::add_uav: a resource kind is required");
                                             return ResourceId{};
                                         }
                                         if (desc.range_size == 0u) {
                                             _impl->error("Builder::add_uav: range size must be non-zero");
                                             return ResourceId{};
                                         }
                                         if (desc.kind == ResourceKind::TextureCube ||
                                             desc.kind == ResourceKind::TextureCubeArray) {
                                             _impl->error("Builder::add_uav: cube textures cannot be used as UAVs");
                                             return ResourceId{};
                                         }
                                         if (desc.kind == ResourceKind::CBuffer ||
                                             desc.kind == ResourceKind::Sampler ||
                                             desc.kind == ResourceKind::TBuffer ||
                                             desc.kind == ResourceKind::RTAccelerationStructure) {
                                             _impl->error("Builder::add_uav: the resource kind cannot be used as "
                                                          "an UAV");
                                             return ResourceId{};
                                         }
                                         auto *user_element = desc.struct_type_or_elem_type
                                                                  ? _impl->type(desc.struct_type_or_elem_type)
                                                                  : nullptr;
                                         if (desc.kind == ResourceKind::StructuredBuffer &&
                                             user_element == nullptr) {
                                             _impl->error("Builder::add_uav: structured buffers need an element "
                                                          "type");
                                             return ResourceId{};
                                         }
                                         auto *element = resource_object_element_type(
                                             *_impl->context, desc.kind, desc.comp_type, user_element);
                                         if (element == nullptr) {
                                             _impl->error("Builder::add_uav: invalid component type");
                                             return ResourceId{};
                                         }
                                         auto *object_type = get_or_create_resource_object_type(
                                             *_impl->module, view_of(desc.name), element);
                                         if (object_type == nullptr) {
                                             _impl->error(luisa::format(
                                                 "Builder::add_uav: the type name of resource '{}' is already "
                                                 "taken",
                                                 terminated(desc.name).c_str()));
                                             return ResourceId{};
                                         }
                                         auto *dm = _impl->dxil;
                                         uint32_t count = desc.range_size == UINT32_MAX ? 1u : desc.range_size;
                                         llvm::Type *symbol_type = object_type;
                                         if (count > 1u) {
                                             symbol_type = llvm::ArrayType::get(object_type, count);
                                         }
                                         auto *global = new llvm::GlobalVariable(
                                             *_impl->module, symbol_type, /*isConstant=*/false,
                                             llvm::GlobalValue::ExternalLinkage,
                                             /*Initializer=*/nullptr, string_ref(desc.name), nullptr,
                                             llvm::GlobalVariable::NotThreadLocal,
                                             hlsl::DXIL::kDefaultAddrSpace);
                                         // Allocated with the global operator new: hlsl::DxilModule stores it in a
        // std::unique_ptr, which must release it through the same heap.
        auto resource = std::make_unique<hlsl::DxilResource>();
                                         resource->SetRW(true);// UAV class
                                         resource->SetKind(dxil_resource_kind(desc.kind));
                                         resource->SetCompType(dxil_comp_type(desc.comp_type));
                                         resource->SetSampleCount(desc.sample_count);
                                         resource->SetElementStride(
                                             desc.kind == ResourceKind::RawBuffer
                                                 ? 1u
                                                 : (desc.kind == ResourceKind::StructuredBuffer
                                                        ? (desc.struct_stride == 0u ? 4u : desc.struct_stride)
                                                        : 4u));
                                         resource->SetGloballyCoherent(desc.is_globally_coherent);
                                         resource->SetHasCounter(desc.has_counter);
                                         resource->SetROV(desc.is_rov);
                                         resource->SetGlobalName(std_string(desc.name));
                                         resource->SetGlobalSymbol(global);
                                         resource->SetHLSLType(global->getType());
                                         resource->SetLowerBound(desc.reg_slot);
                                         resource->SetRangeSize(desc.range_size);
                                         resource->SetSpaceID(desc.reg_space);
                                         auto index = static_cast<uint32_t>(dm->GetUAVs().size());
                                         resource->SetID(index);
                                         dm->AddUAV(std::unique_ptr<hlsl::DxilResource>{resource.release()});
                                         dm->GetLLVMUsed().push_back(global);
                                         Impl::ResourceEntry entry;
                                         entry.res_class = ResourceClass::UAV;
                                         entry.index = index;
                                         entry.global = global;
                                         entry.element_type = object_type;
                                         entry.range_size = desc.range_size;
                                         _impl->resources.push_back(entry);
                                         return ResourceId{static_cast<uint32_t>(_impl->resources.size())};
                                     });
}

ResourceId Builder::add_sampler(const SamplerDesc &desc) noexcept {
    return guarded_value<ResourceId>(_impl->diagnostics, "Builder::add_sampler", ResourceId{},
                                     [this, &desc] {
                                         if (!_impl->require_module("Builder::add_sampler")) {
                                             return ResourceId{};
                                         }
                                         if (desc.name.empty()) {
                                             _impl->error("Builder::add_sampler: a resource name is required");
                                             return ResourceId{};
                                         }
                                         if (desc.range_size == 0u) {
                                             _impl->error("Builder::add_sampler: range size must be non-zero");
                                             return ResourceId{};
                                         }
                                         auto *object_type = get_or_create_resource_object_type(
                                             *_impl->module, view_of(desc.name),
                                             llvm::Type::getInt32Ty(*_impl->context));
                                         if (object_type == nullptr) {
                                             _impl->error(luisa::format(
                                                 "Builder::add_sampler: the type name of sampler '{}' is already "
                                                 "taken",
                                                 terminated(desc.name).c_str()));
                                             return ResourceId{};
                                         }
                                         auto *dm = _impl->dxil;
                                         uint32_t count = desc.range_size == UINT32_MAX ? 1u : desc.range_size;
                                         llvm::Type *symbol_type = object_type;
                                         if (count > 1u) {
                                             symbol_type = llvm::ArrayType::get(object_type, count);
                                         }
                                         auto *global = new llvm::GlobalVariable(
                                             *_impl->module, symbol_type, /*isConstant=*/false,
                                             llvm::GlobalValue::ExternalLinkage,
                                             /*Initializer=*/nullptr, string_ref(desc.name), nullptr,
                                             llvm::GlobalVariable::NotThreadLocal,
                                             hlsl::DXIL::kDefaultAddrSpace);
                                         // Allocated with the global operator new: hlsl::DxilModule stores it in a
        // std::unique_ptr, which must release it through the same heap.
        auto resource = std::make_unique<hlsl::DxilSampler>();
                                         resource->SetKind(hlsl::DXIL::ResourceKind::Sampler);
                                         resource->SetSamplerKind(dxil_sampler_kind(desc.kind));
                                         resource->SetGlobalName(std_string(desc.name));
                                         resource->SetGlobalSymbol(global);
                                         resource->SetHLSLType(global->getType());
                                         resource->SetLowerBound(desc.reg_slot);
                                         resource->SetRangeSize(desc.range_size);
                                         resource->SetSpaceID(desc.reg_space);
                                         auto index = static_cast<uint32_t>(dm->GetSamplers().size());
                                         resource->SetID(index);
                                         dm->AddSampler(std::unique_ptr<hlsl::DxilSampler>{resource.release()});
                                         dm->GetLLVMUsed().push_back(global);
                                         Impl::ResourceEntry entry;
                                         entry.res_class = ResourceClass::Sampler;
                                         entry.index = index;
                                         entry.global = global;
                                         entry.element_type = object_type;
                                         entry.range_size = desc.range_size;
                                         _impl->resources.push_back(entry);
                                         return ResourceId{static_cast<uint32_t>(_impl->resources.size())};
                                     });
}

ValueId Builder::create_resource_handle(ResourceId resource, ValueId array_index,
                                        bool non_uniform) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::create_resource_handle", ValueId{},
                                  [this, resource, array_index, non_uniform] {
                                      if (!_impl->require_module("Builder::create_resource_handle")) {
                                          return ValueId{};
                                      }
                                      if (resource.id == 0u || resource.id > _impl->resources.size()) {
                                          _impl->error("Builder::create_resource_handle: invalid resource handle");
                                          return ValueId{};
                                      }
                                      if (!_impl->require_open_block("Builder::create_resource_handle")) {
                                          return ValueId{};
                                      }
                                      const auto &entry = _impl->resources[resource.id - 1u];
                                      if (entry.global == nullptr) {
                                          _impl->error("Builder::create_resource_handle: the resource has no "
                                                       "global symbol");
                                          return ValueId{};
                                      }
                                      auto *object_type = entry.element_type;
                                      auto *op_object = _impl->dxil->GetOP();
                                      auto op = hlsl::OP::OpCode::CreateHandleForLib;
                                      if (!hlsl::OP::IsOverloadLegal(op, object_type)) {
                                          _impl->error("Builder::create_resource_handle: unsupported resource "
                                                       "object type");
                                          return ValueId{};
                                      }
                                      auto *callee = op_object->GetOpFunc(op, object_type);
                                      if (callee == nullptr) {
                                          _impl->error("Builder::create_resource_handle: failed to create the "
                                                       "dx.op.createHandleForLib intrinsic");
                                          return ValueId{};
                                      }
                                      auto *ir = _impl->ir.get();
                                      llvm::Value *pointer = entry.global;
                                      if (static_cast<bool>(array_index)) {
                                          auto *index = _impl->value(array_index);
                                          if (index == nullptr || !index->getType()->isIntegerTy(32u)) {
                                              _impl->error("Builder::create_resource_handle: the array index must "
                                                           "be an i32 value");
                                              return ValueId{};
                                          }
                                          if (entry.range_size <= 1u) {
                                              _impl->error("Builder::create_resource_handle: the resource is not "
                                                           "an array");
                                              return ValueId{};
                                          }
                                          // `DxilLowerCreateHandleForLib` matches `load` instructions whose
                                          // pointer operand is a two-index GEP of the resource symbol.
                                          llvm::Value *indices[] = {llvm::ConstantInt::get(
                                                                        llvm::Type::getInt32Ty(*_impl->context), 0u),
                                                                    index};
                                          pointer = ir->CreateGEP(entry.global, indices);
                                          if (non_uniform) {
                                              if (auto *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(pointer)) {
                                                  // The lowering pass reads (and clears) this marker to emit the
                                                  // non-uniform createHandle/createHandleFromBinding variant.
                                                  hlsl::DxilMDHelper::MarkNonUniform(gep);
                                              }
                                          }
                                      } else if (non_uniform) {
                                          // For non-array resources the index is a compile-time constant, so the
                                          // generated handle is always uniform; nothing to mark.
                                      }
                                      auto *loaded = ir->CreateLoad(pointer);
                                      llvm::Value *args[] = {_impl->i32(static_cast<uint32_t>(op)), loaded};
                                      auto *handle = ir->CreateCall(callee, args);
                                      return _impl->push_value(handle);
                                  });
}

ValueId Builder::create_handle_from_heap(ValueId heap_index, bool is_sampler_heap,
                                         bool non_uniform) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::create_handle_from_heap", ValueId{},
                                  [this, heap_index, is_sampler_heap, non_uniform] {
                                      if (!_impl->require_module("Builder::create_handle_from_heap")) {
                                          return ValueId{};
                                      }
                                      if (!_impl->model.at_least(6u, 6u)) {
                                          _impl->error("Builder::create_handle_from_heap: dynamic descriptor heaps "
                                                       "require shader model 6.6+");
                                          return ValueId{};
                                      }
                                      auto *index = _impl->value(heap_index);
                                      if (index == nullptr || !index->getType()->isIntegerTy(32u)) {
                                          _impl->error("Builder::create_handle_from_heap: the heap index must be "
                                                       "an i32 value");
                                          return ValueId{};
                                      }
                                      llvm::Value *args[] = {index,
                                                             _impl->i1(is_sampler_heap),
                                                             _impl->i1(non_uniform)};
                                      auto *call = _impl->emit_dxil_op(
                                          hlsl::OP::OpCode::CreateHandleFromHeap,
                                          llvm::Type::getVoidTy(*_impl->context), args,
                                          "Builder::create_handle_from_heap",
                                          llvm::Twine{"dx.op.createHandleFromHeap"});
                                      return call == nullptr ? ValueId{} : _impl->push_value(call);
                                  });
}

ValueId Builder::annotate_handle(ValueId handle, const ResourcePropertiesDesc &props) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::annotate_handle", ValueId{},
                                  [this, handle, &props] {
                                      if (!_impl->require_module("Builder::annotate_handle")) {
                                          return ValueId{};
                                      }
                                      if (!_impl->model.at_least(6u, 6u)) {
                                          _impl->error("Builder::annotate_handle: dx.op.annotateHandle requires "
                                                       "shader model 6.6+");
                                          return ValueId{};
                                      }
                                      auto *value = _impl->value(handle);
                                      if (value == nullptr ||
                                          value->getType() != _impl->dxil->GetOP()->GetHandleType()) {
                                          _impl->error("Builder::annotate_handle: the annotated value must be a "
                                                       "%dx.types.Handle");
                                          return ValueId{};
                                      }
                                      if (props.kind == ResourceKind::Invalid) {
                                          _impl->error("Builder::annotate_handle: a resource kind is required");
                                          return ValueId{};
                                      }
                                      hlsl::DxilResourceProperties properties;
                                      properties.setResourceKind(dxil_resource_kind(props.kind));
                                      properties.Basic.IsUAV = props.res_class == ResourceClass::UAV;
                                      properties.Basic.IsROV = props.is_uav_rov ? 1u : 0u;
                                      properties.Basic.IsGloballyCoherent =
                                          props.is_uav_globally_coherent ? 1u : 0u;
                                      if (props.kind == ResourceKind::Sampler ||
                                          props.res_class == ResourceClass::Sampler) {
                                          properties.Basic.SamplerCmpOrHasCounter =
                                              props.sampler_kind == SamplerKind::Comparison ? 1u : 0u;
                                      } else if (props.kind == ResourceKind::StructuredBuffer) {
                                          properties.Basic.SamplerCmpOrHasCounter =
                                              props.is_uav_counter ? 1u : 0u;
                                          properties.StructStrideInBytes = props.struct_stride;
                                      } else if (props.kind != ResourceKind::RawBuffer &&
                                                 props.kind != ResourceKind::CBuffer &&
                                                 props.kind != ResourceKind::RTAccelerationStructure) {
                                          properties.Typed.CompType =
                                              static_cast<uint8_t>(props.comp_type);
                                          properties.Typed.CompCount =
                                              props.comp_count == 0u ? 4u : props.comp_count;
                                      }
                                      auto *constant = hlsl::resource_helper::getAsConstant(
                                          properties,
                                          _impl->dxil->GetOP()->GetResourcePropertiesType(),
                                          *_impl->dxil->GetShaderModel());
                                      if (constant == nullptr) {
                                          _impl->error("Builder::annotate_handle: failed to build the "
                                                       "%dx.types.ResourceProperties constant");
                                          return ValueId{};
                                      }
                                      llvm::Value *args[] = {value, constant};
                                      auto *call = _impl->emit_dxil_op(
                                          hlsl::OP::OpCode::AnnotateHandle,
                                          llvm::Type::getVoidTy(*_impl->context), args,
                                          "Builder::annotate_handle", llvm::Twine{"dx.op.annotateHandle"});
                                      return call == nullptr ? ValueId{} : _impl->push_value(call);
                                  });
}// ===========================================================================
// 4.4 Signatures & root signatures
// ===========================================================================

namespace {

//! Validates the parts of a signature element description that would otherwise
//! reach DXASSERTs inside the vendored code.
[[nodiscard]] bool validate_signature_element(const SignatureElementDesc &desc,
                                             Diagnostics &diags,
                                             luisa::string_view where) noexcept {
    auto fail = [&](luisa::string_view why) {
        luisa::string message{where.data(), where.size()};
        message.append(": ");
        message.append(why.data(), why.size());
        diag_error(diags, view_of(message));
        return false;
    };
    if (desc.semantic_name.empty() && desc.kind == SemanticKind::Arbitrary) {
        return fail("arbitrary semantics need a semantic name");
    }
    if (desc.kind == SemanticKind::Invalid) {
        return fail("invalid semantic kind");
    }
    if (desc.comp_type == CompType::Invalid) {
        return fail("invalid component type");
    }
    if (desc.rows == 0u) {
        return fail("row count must be non-zero");
    }
    if (desc.cols == 0u || desc.cols > 4u) {
        return fail("column count must be in [1, 4]");
    }
    if (desc.interp_mode == InterpolationMode::Invalid) {
        return fail("invalid interpolation mode");
    }
    if (desc.stream >= hlsl::DXIL::kNumOutputStreams) {
        return fail("output stream index out of range");
    }
    return true;
}

[[nodiscard]] bool signatures_disallowed(const ShaderModel &model) noexcept {
    return model.is_compute() || model.is_amplification() || model.is_library() || model.is_node();
}

}// namespace

uint32_t Builder::add_input_signature_element(const SignatureElementDesc &desc) noexcept {
    return guarded_value<uint32_t>(_impl->diagnostics, "Builder::add_input_signature_element",
                                   UINT32_MAX, [this, &desc] {
                                       if (!_impl->require_module("Builder::add_input_signature_element")) {
                                           return UINT32_MAX;
                                       }
                                       if (signatures_disallowed(_impl->model)) {
                                           _impl->error("Builder::add_input_signature_element: this stage has no "
                                                        "input signature");
                                           return UINT32_MAX;
                                       }
                                       if (!validate_signature_element(desc, _impl->diagnostics,
                                                                       "Builder::add_input_signature_element")) {
                                           return UINT32_MAX;
                                       }
                                       auto *signature = _impl->entry_signature("Builder::add_input_signature_element");
                                       if (signature == nullptr) { return UINT32_MAX; }
                                       auto id = _impl->append_signature_element(
                                           signature->InputSignature, desc,
                                           "Builder::add_input_signature_element");
                                       if (id == UINT32_MAX) {
                                           _impl->error("Builder::add_input_signature_element: failed to append the "
                                                        "signature element");
                                           return UINT32_MAX;
                                       }
                                       if (auto *entry = _impl->find_library_entry(
                                               _impl->library_signature_target)) {
                                           entry->signatures.input.push_back(desc);
                                       }
                                       _impl->signatures_packed = false;
                                       return id;
                                   });
}

uint32_t Builder::add_output_signature_element(const SignatureElementDesc &desc) noexcept {
    return guarded_value<uint32_t>(_impl->diagnostics, "Builder::add_output_signature_element",
                                   UINT32_MAX, [this, &desc] {
                                       if (!_impl->require_module("Builder::add_output_signature_element")) {
                                           return UINT32_MAX;
                                       }
                                       if (signatures_disallowed(_impl->model)) {
                                           _impl->error("Builder::add_output_signature_element: this stage has no "
                                                        "output signature");
                                           return UINT32_MAX;
                                       }
                                       if (!validate_signature_element(desc, _impl->diagnostics,
                                                                       "Builder::add_output_signature_element")) {
                                           return UINT32_MAX;
                                       }
                                       auto *signature = _impl->entry_signature("Builder::add_output_signature_element");
                                       if (signature == nullptr) { return UINT32_MAX; }
                                       auto id = _impl->append_signature_element(
                                           signature->OutputSignature, desc,
                                           "Builder::add_output_signature_element");
                                       if (id == UINT32_MAX) {
                                           _impl->error("Builder::add_output_signature_element: failed to append the "
                                                        "signature element");
                                           return UINT32_MAX;
                                       }
                                       if (auto *entry = _impl->find_library_entry(
                                               _impl->library_signature_target)) {
                                           entry->signatures.output.push_back(desc);
                                       }
                                       _impl->signatures_packed = false;
                                       return id;
                                   });
}

uint32_t Builder::add_patch_constant_signature_element(const SignatureElementDesc &desc) noexcept {
    return guarded_value<uint32_t>(_impl->diagnostics,
                                   "Builder::add_patch_constant_signature_element", UINT32_MAX,
                                   [this, &desc] {
                                       if (!_impl->require_module(
                                               "Builder::add_patch_constant_signature_element")) {
                                           return UINT32_MAX;
                                       }
                                       if (_impl->model.kind != ShaderKind::Hull &&
                                           _impl->model.kind != ShaderKind::Domain &&
                                           _impl->model.kind != ShaderKind::Mesh) {
                                           _impl->error("Builder::add_patch_constant_signature_element: this stage "
                                                        "has no patch constant signature");
                                           return UINT32_MAX;
                                       }
                                       if (!validate_signature_element(
                                               desc, _impl->diagnostics,
                                               "Builder::add_patch_constant_signature_element")) {
                                           return UINT32_MAX;
                                       }
                                       auto *signature = _impl->entry_signature(
                                           "Builder::add_patch_constant_signature_element");
                                       if (signature == nullptr) { return UINT32_MAX; }
                                       auto id = _impl->append_signature_element(
                                           signature->PatchConstOrPrimSignature, desc,
                                           "Builder::add_patch_constant_signature_element");
                                       if (id == UINT32_MAX) {
                                           _impl->error("Builder::add_patch_constant_signature_element: failed to "
                                                        "append the signature element");
                                           return UINT32_MAX;
                                       }
                                       if (auto *entry = _impl->find_library_entry(
                                               _impl->library_signature_target)) {
                                           entry->signatures.patch.push_back(desc);
                                       }
                                       _impl->signatures_packed = false;
                                       return id;
                                   });
}

bool Builder::pack_signatures() noexcept {
    return guarded_value<bool>(_impl->diagnostics, "Builder::pack_signatures", false, [this] {
        if (!_impl->require_module("Builder::pack_signatures")) { return false; }
        // DXIL::PackingStrategy::PrefixStable mirrors the DXC default and keeps
        // already packed locations stable when elements are appended later.
        // Signatures that declare no element are skipped: an unused signature
        // (PatchConstOrPrim on vs/ps, or both signatures of a compute entry) has
        // DXIL::SigPointKind::Invalid, and DxilPackSignatureElement.cpp trips its
        // "unexpected PackingKind" DXASSERT for that kind. DXC only ever packs
        // the signatures the entry point actually declares, so this is a no-op.
        auto pack_one = [](hlsl::DxilSignature &signature) noexcept {
            if (signature.GetElements().empty()) { return; }
            (void)hlsl::PackDxilSignature(signature,
                                          hlsl::DXIL::PackingStrategy::PrefixStable);
        };
        auto pack = [&pack_one](hlsl::DxilEntrySignature &signature) noexcept {
            pack_one(signature.InputSignature);
            pack_one(signature.OutputSignature);
            pack_one(signature.PatchConstOrPrimSignature);
        };
        auto *dm = _impl->dxil;
        if (_impl->is_library()) {
            for (const auto &entry : _impl->library_entries) {
                if (dm->HasDxilEntryProps(entry.function)) {
                    pack(dm->GetDxilEntrySignature(entry.function));
                }
            }
        } else {
            auto *signature = _impl->entry_signature("Builder::pack_signatures");
            if (signature == nullptr) { return false; }
            pack(*signature);
        }
        _impl->signatures_packed = true;
        return true;
    });
}

void Builder::set_serialized_root_signature(luisa::span<const std::byte> bytes) noexcept {
    guarded_call(_impl->diagnostics, "Builder::set_serialized_root_signature", [this, bytes] {
        if (!_impl->require_module("Builder::set_serialized_root_signature")) { return; }
        std::vector<uint8_t> serialized;
        serialized.reserve(bytes.size());
        for (auto byte : bytes) {
            serialized.push_back(static_cast<uint8_t>(byte));
        }
        _impl->dxil->ResetSerializedRootSignature(serialized);
    });
}

bool Builder::set_root_signature(const RootSignatureDesc &desc) noexcept {
    // The DXC root-signature serializer allocates through the thread allocator
    // (DxilRootSignatureSerializer.cpp: CDxcMallocHeapPtr), so it must be
    // installed even though this call runs outside build().
    detail::ScopedThreadMalloc thread_malloc;
    ensure_thread_file_system();
    return guarded_value<bool>(_impl->diagnostics, "Builder::set_root_signature", false, [this, &desc] {
        if (!_impl->require_module("Builder::set_root_signature")) { return false; }
        if (!desc.is_valid()) {
            _impl->error("Builder::set_root_signature: the descriptor is not a valid root signature");
            return false;
        }
        // The serializer verifies the descriptor and writes the DXIL/D3D12 byte
        // layout consumed by DxilModule::ResetSerializedRootSignature.
        auto *versioned = new hlsl::DxilVersionedRootSignatureDesc{};
        std::memset(versioned, 0, sizeof(*versioned));
        if (desc.version == RootSignatureVersion::Version_1_0) {
            versioned->Version = hlsl::DxilRootSignatureVersion::Version_1_0;
            auto &out = versioned->Desc_1_0;
            out.Flags = static_cast<hlsl::DxilRootSignatureFlags>(
                static_cast<uint32_t>(desc.flags));
            out.NumParameters = static_cast<uint32_t>(desc.parameters.size());
            if (!desc.parameters.empty()) {
                out.pParameters = new hlsl::DxilRootParameter[desc.parameters.size()]();
            }
            for (auto i = 0u; i < desc.parameters.size(); i++) {
                const auto &in = desc.parameters[i];
                auto &parameter = out.pParameters[i];
                parameter.ShaderVisibility = static_cast<hlsl::DxilShaderVisibility>(
                    static_cast<uint32_t>(in.visibility));
                switch (in.parameter_type) {
                    case RootParameterType::DescriptorTable: {
                        parameter.ParameterType = hlsl::DxilRootParameterType::DescriptorTable;
                        parameter.DescriptorTable.NumDescriptorRanges =
                            static_cast<uint32_t>(in.ranges.size());
                        parameter.DescriptorTable.pDescriptorRanges =
                            new hlsl::DxilDescriptorRange[in.ranges.size()];
                        for (auto r = 0u; r < in.ranges.size(); r++) {
                            const auto &range_in = in.ranges[r];
                            auto &range_out = parameter.DescriptorTable.pDescriptorRanges[r];
                            range_out.RangeType = static_cast<hlsl::DxilDescriptorRangeType>(
                                static_cast<uint32_t>(range_in.range_type));
                            range_out.NumDescriptors = range_in.num_descriptors;
                            range_out.BaseShaderRegister = range_in.base_shader_register;
                            range_out.RegisterSpace = range_in.register_space;
                            range_out.OffsetInDescriptorsFromTableStart =
                                range_in.offset_in_descriptors_from_table_start;
                        }
                        break;
                    }
                    case RootParameterType::Constants32Bit:
                        parameter.ParameterType = hlsl::DxilRootParameterType::Constants32Bit;
                        parameter.Constants.Num32BitValues = in.num_32bit_values;
                        parameter.Constants.ShaderRegister = in.shader_register;
                        parameter.Constants.RegisterSpace = in.register_space;
                        break;
                    case RootParameterType::CBV:
                    case RootParameterType::SRV:
                    case RootParameterType::UAV: {
                        parameter.ParameterType = static_cast<hlsl::DxilRootParameterType>(
                            static_cast<uint32_t>(in.parameter_type));
                        parameter.Descriptor.ShaderRegister = in.shader_register;
                        parameter.Descriptor.RegisterSpace = in.register_space;
                        break;
                    }
                    default:
                        hlsl::DeleteRootSignature(versioned);
                        _impl->error("Builder::set_root_signature: unsupported root parameter type");
                        return false;
                }
            }
            if (!desc.static_samplers.empty()) {
                out.NumStaticSamplers = static_cast<uint32_t>(desc.static_samplers.size());
                out.pStaticSamplers = new hlsl::DxilStaticSamplerDesc[desc.static_samplers.size()]();
                for (auto i = 0u; i < desc.static_samplers.size(); i++) {
                    const auto &in = desc.static_samplers[i];
                    auto &sampler = out.pStaticSamplers[i];
                    sampler.Filter = static_cast<hlsl::DxilFilter>(static_cast<uint32_t>(in.filter));
                    sampler.AddressU = static_cast<hlsl::DxilTextureAddressMode>(
                        static_cast<uint32_t>(in.address_u));
                    sampler.AddressV = static_cast<hlsl::DxilTextureAddressMode>(
                        static_cast<uint32_t>(in.address_v));
                    sampler.AddressW = static_cast<hlsl::DxilTextureAddressMode>(
                        static_cast<uint32_t>(in.address_w));
                    sampler.MipLODBias = in.mip_lod_bias;
                    sampler.MaxAnisotropy = in.max_anisotropy;
                    sampler.ComparisonFunc = static_cast<hlsl::DxilComparisonFunc>(
                        static_cast<uint32_t>(in.comparison_func));
                    sampler.BorderColor = static_cast<hlsl::DxilStaticBorderColor>(
                        static_cast<uint32_t>(in.border_color));
                    sampler.MinLOD = in.min_lod;
                    sampler.MaxLOD = in.max_lod;
                    sampler.ShaderRegister = in.shader_register;
                    sampler.RegisterSpace = in.register_space;
                    sampler.ShaderVisibility = static_cast<hlsl::DxilShaderVisibility>(
                        static_cast<uint32_t>(in.visibility));
                }
            }
        } else {
            versioned->Version = hlsl::DxilRootSignatureVersion::Version_1_1;
            auto &out = versioned->Desc_1_1;
            out.Flags = static_cast<hlsl::DxilRootSignatureFlags>(
                static_cast<uint32_t>(desc.flags));
            out.NumParameters = static_cast<uint32_t>(desc.parameters.size());
            if (!desc.parameters.empty()) {
                out.pParameters = new hlsl::DxilRootParameter1[desc.parameters.size()]();
            }
            for (auto i = 0u; i < desc.parameters.size(); i++) {
                const auto &in = desc.parameters[i];
                auto &parameter = out.pParameters[i];
                parameter.ShaderVisibility = static_cast<hlsl::DxilShaderVisibility>(
                    static_cast<uint32_t>(in.visibility));
                switch (in.parameter_type) {
                    case RootParameterType::DescriptorTable: {
                        parameter.ParameterType = hlsl::DxilRootParameterType::DescriptorTable;
                        parameter.DescriptorTable.NumDescriptorRanges =
                            static_cast<uint32_t>(in.ranges.size());
                        parameter.DescriptorTable.pDescriptorRanges =
                            new hlsl::DxilDescriptorRange1[in.ranges.size()];
                        for (auto r = 0u; r < in.ranges.size(); r++) {
                            const auto &range_in = in.ranges[r];
                            auto &range_out = parameter.DescriptorTable.pDescriptorRanges[r];
                            range_out.RangeType = static_cast<hlsl::DxilDescriptorRangeType>(
                                static_cast<uint32_t>(range_in.range_type));
                            range_out.NumDescriptors = range_in.num_descriptors;
                            range_out.BaseShaderRegister = range_in.base_shader_register;
                            range_out.RegisterSpace = range_in.register_space;
                            range_out.Flags = static_cast<hlsl::DxilDescriptorRangeFlags>(
                                static_cast<uint32_t>(range_in.flags));
                            range_out.OffsetInDescriptorsFromTableStart =
                                range_in.offset_in_descriptors_from_table_start;
                        }
                        break;
                    }
                    case RootParameterType::Constants32Bit:
                        parameter.ParameterType = hlsl::DxilRootParameterType::Constants32Bit;
                        parameter.Constants.Num32BitValues = in.num_32bit_values;
                        parameter.Constants.ShaderRegister = in.shader_register;
                        parameter.Constants.RegisterSpace = in.register_space;
                        break;
                    case RootParameterType::CBV:
                    case RootParameterType::SRV:
                    case RootParameterType::UAV: {
                        parameter.ParameterType = static_cast<hlsl::DxilRootParameterType>(
                            static_cast<uint32_t>(in.parameter_type));
                        parameter.Descriptor.ShaderRegister = in.shader_register;
                        parameter.Descriptor.RegisterSpace = in.register_space;
                        parameter.Descriptor.Flags = hlsl::DxilRootDescriptorFlags::DataVolatile;
                        break;
                    }
                    default:
                        hlsl::DeleteRootSignature(versioned);
                        _impl->error("Builder::set_root_signature: unsupported root parameter type");
                        return false;
                }
            }
            if (!desc.static_samplers.empty()) {
                out.NumStaticSamplers = static_cast<uint32_t>(desc.static_samplers.size());
                out.pStaticSamplers = new hlsl::DxilStaticSamplerDesc[desc.static_samplers.size()];
                for (auto i = 0u; i < desc.static_samplers.size(); i++) {
                    const auto &in = desc.static_samplers[i];
                    auto &sampler = out.pStaticSamplers[i];
                    sampler.Filter = static_cast<hlsl::DxilFilter>(static_cast<uint32_t>(in.filter));
                    sampler.AddressU = static_cast<hlsl::DxilTextureAddressMode>(
                        static_cast<uint32_t>(in.address_u));
                    sampler.AddressV = static_cast<hlsl::DxilTextureAddressMode>(
                        static_cast<uint32_t>(in.address_v));
                    sampler.AddressW = static_cast<hlsl::DxilTextureAddressMode>(
                        static_cast<uint32_t>(in.address_w));
                    sampler.MipLODBias = in.mip_lod_bias;
                    sampler.MaxAnisotropy = in.max_anisotropy;
                    sampler.ComparisonFunc = static_cast<hlsl::DxilComparisonFunc>(
                        static_cast<uint32_t>(in.comparison_func));
                    sampler.BorderColor = static_cast<hlsl::DxilStaticBorderColor>(
                        static_cast<uint32_t>(in.border_color));
                    sampler.MinLOD = in.min_lod;
                    sampler.MaxLOD = in.max_lod;
                    sampler.ShaderRegister = in.shader_register;
                    sampler.RegisterSpace = in.register_space;
                    sampler.ShaderVisibility = static_cast<hlsl::DxilShaderVisibility>(
                        static_cast<uint32_t>(in.visibility));
                }
            }
        }
        // NOTE: hlsl::RootSignatureHandle::EnsureSerializedAvailable() passes a
        // null ppErrorBlob down to hlsl::SerializeRootSignature(), which stores
        // through it unconditionally, so the serializer is invoked directly with
        // a real error blob and the descriptor is released by hand.
        CComPtr<IDxcBlob> serialized_blob;
        CComPtr<IDxcBlobEncoding> error_blob;
        hlsl::SerializeRootSignature(versioned, &serialized_blob, &error_blob,
                                    /*bAllowReservedRegisterSpace=*/false);
        if (serialized_blob.p == nullptr) {
            if (error_blob.p != nullptr) {
                auto *text = static_cast<const char *>(error_blob.p->GetBufferPointer());
                auto size = error_blob.p->GetBufferSize();
                if (text != nullptr && size != 0u) {
                    detail::append_diag(_impl->diagnostics, DiagnosticSeverity::Error,
                                        luisa::string_view{text, static_cast<size_t>(size)});
                }
            }
            hlsl::DeleteRootSignature(versioned);
            _impl->error("Builder::set_root_signature: failed to serialize the root signature");
            return false;
        }
        const uint8_t *serialized_begin =
            static_cast<const uint8_t *>(serialized_blob.p->GetBufferPointer());
        size_t serialized_length =
            static_cast<size_t>(serialized_blob.p->GetBufferSize());
        std::vector<uint8_t> serialized(serialized_begin, serialized_begin + serialized_length);
        hlsl::DeleteRootSignature(versioned);
        _impl->dxil->ResetSerializedRootSignature(serialized);
        return true;
    });
}

// ===========================================================================
// 4.5 Functions, basic blocks & control flow
// ===========================================================================

FunctionId Builder::make_function(TypeId fn_type, luisa::string_view name,
                                  Linkage linkage, bool always_inline) noexcept {
    return guarded_value<FunctionId>(_impl->diagnostics, "Builder::make_function", FunctionId{},
                                     [this, fn_type, name, linkage, always_inline] {
                                         if (!_impl->require_module("Builder::make_function")) {
                                             return FunctionId{};
                                         }
                                         auto *type = _impl->type(fn_type);
                                         if (type == nullptr || !type->isFunctionTy()) {
                                             _impl->error("Builder::make_function: invalid function type");
                                             return FunctionId{};
                                         }
                                         auto *function = llvm::Function::Create(
                                             llvm::cast<llvm::FunctionType>(type),
                                             llvm_linkage(linkage), string_ref(name),
                                             _impl->module.get());
                                         if (always_inline) {
                                             function->addFnAttr(llvm::Attribute::AlwaysInline);
                                         }
                                         function->setCallingConv(llvm::CallingConv::C);
                                         function->addFnAttr(llvm::Attribute::NoUnwind);
                                         if (_impl->denorm_value != nullptr) {
                                             function->addFnAttr(hlsl::DXIL::kFP32DenormKindString,
                                                                 _impl->denorm_value);
                                         }
                                         return FunctionId{_impl->functions.push(function)};
                                     });
}

ValueId Builder::function_param(FunctionId fn, uint32_t index) const noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::function_param", ValueId{},
                                  [this, fn, index] {
                                      auto *function = _impl->function(fn);
                                      if (function == nullptr) {
                                          _impl->error("Builder::function_param: invalid function handle");
                                          return ValueId{};
                                      }
                                      if (index >= function->arg_size()) {
                                          _impl->error(luisa::format(
                                              "Builder::function_param: parameter index {} out of range",
                                              index));
                                          return ValueId{};
                                      }
                                      auto it = function->arg_begin();
                                      std::advance(it, index);
                                      return _impl->push_value(&*it);
                                  });
}

BlockId Builder::make_block(FunctionId fn, luisa::string_view name) noexcept {
    return guarded_value<BlockId>(_impl->diagnostics, "Builder::make_block", BlockId{},
                                  [this, fn, name] {
                                      auto *function = _impl->function(fn);
                                      if (function == nullptr) {
                                          _impl->error("Builder::make_block: invalid function handle");
                                          return BlockId{};
                                      }
                                      auto *block = llvm::BasicBlock::Create(*_impl->context,
                                                                            string_ref(name), function);
                                      return BlockId{_impl->blocks.push(block)};
                                  });
}

void Builder::set_build_point(BlockId block) noexcept {
    guarded_call(_impl->diagnostics, "Builder::set_build_point", [this, block] {
        auto *bb = _impl->block(block);
        if (bb == nullptr) {
            _impl->error("Builder::set_build_point: invalid block handle");
            return;
        }
        _impl->set_build_point(bb, block);
    });
}

BlockId Builder::build_point() const noexcept { return _impl->current_block_id; }

bool Builder::is_current_block_terminated() const noexcept {
    return _impl->is_current_block_terminated();
}

void Builder::create_branch(BlockId target) noexcept {
    guarded_call(_impl->diagnostics, "Builder::create_branch", [this, target] {
        auto *block = _impl->block(target);
        if (block == nullptr) {
            _impl->error("Builder::create_branch: invalid target block");
            return;
        }
        if (!_impl->require_open_block("Builder::create_branch")) { return; }
        _impl->ir->CreateBr(block);
    });
}

void Builder::create_cond_branch(ValueId cond, BlockId true_block, BlockId false_block) noexcept {
    guarded_call(_impl->diagnostics, "Builder::create_cond_branch", [this, cond, true_block, false_block] {
        auto *condition = _impl->value(cond);
        auto *if_true = _impl->block(true_block);
        auto *if_false = _impl->block(false_block);
        if (condition == nullptr || !condition->getType()->isIntegerTy(1u)) {
            _impl->error("Builder::create_cond_branch: the condition must be an i1 value");
            return;
        }
        if (if_true == nullptr || if_false == nullptr) {
            _impl->error("Builder::create_cond_branch: invalid target block");
            return;
        }
        if (!_impl->require_open_block("Builder::create_cond_branch")) { return; }
        _impl->ir->CreateCondBr(condition, if_true, if_false);
    });
}

ValueId Builder::create_switch(ValueId cond, BlockId default_block,
                               uint32_t num_cases_hint) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::create_switch", ValueId{},
                                  [this, cond, default_block, num_cases_hint] {
                                      auto *condition = _impl->value(cond);
                                      auto *default_target = _impl->block(default_block);
                                      if (condition == nullptr || !condition->getType()->isIntegerTy()) {
                                          _impl->error("Builder::create_switch: the selector must be an integer");
                                          return ValueId{};
                                      }
                                      if (default_target == nullptr) {
                                          _impl->error("Builder::create_switch: invalid default block");
                                          return ValueId{};
                                      }
                                      if (!_impl->require_open_block("Builder::create_switch")) {
                                          return ValueId{};
                                      }
                                      auto *instruction = _impl->ir->CreateSwitch(
                                          condition, default_target, num_cases_hint);
                                      return _impl->push_value(instruction);
                                  });
}

void Builder::add_switch_case(ValueId switch_inst, ValueId case_const, BlockId target) noexcept {
    guarded_call(_impl->diagnostics, "Builder::add_switch_case", [this, switch_inst, case_const, target] {
        auto *instruction = llvm::dyn_cast_or_null<llvm::SwitchInst>(_impl->value(switch_inst));
        auto *constant = llvm::dyn_cast_or_null<llvm::ConstantInt>(_impl->value(case_const));
        auto *block = _impl->block(target);
        if (instruction == nullptr) {
            _impl->error("Builder::add_switch_case: the value is not a switch instruction");
            return;
        }
        if (constant == nullptr) {
            _impl->error("Builder::add_switch_case: the case value must be an integer constant");
            return;
        }
        if (block == nullptr) {
            _impl->error("Builder::add_switch_case: invalid target block");
            return;
        }
        if (constant->getType() != instruction->getCondition()->getType()) {
            _impl->error("Builder::add_switch_case: the case value type does not match the selector");
            return;
        }
        instruction->addCase(constant, block);
    });
}

void Builder::create_return(ValueId value) noexcept {
    guarded_call(_impl->diagnostics, "Builder::create_return", [this, value] {
        if (!_impl->require_open_block("Builder::create_return")) { return; }
        auto *function = _impl->current_block->getParent();
        auto *return_type = function->getReturnType();
        if (return_type->isVoidTy()) {
            if (static_cast<bool>(value)) {
                _impl->error("Builder::create_return: a void function cannot return a value");
                return;
            }
            _impl->ir->CreateRetVoid();
            return;
        }
        auto *return_value = _impl->value(value);
        if (return_value == nullptr) {
            _impl->error("Builder::create_return: missing return value");
            return;
        }
        if (return_value->getType() != return_type) {
            _impl->error("Builder::create_return: the return value type does not match the function");
            return;
        }
        _impl->ir->CreateRet(return_value);
    });
}

void Builder::create_unreachable() noexcept {
    guarded_call(_impl->diagnostics, "Builder::create_unreachable", [this] {
        if (!_impl->require_open_block("Builder::create_unreachable")) { return; }
        _impl->ir->CreateUnreachable();
    });
}

ValueId Builder::create_phi(TypeId type, uint32_t reserved_incoming,
                            luisa::string_view name) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::create_phi", ValueId{},
                                  [this, type, reserved_incoming, name] {
                                      auto *ty = _impl->type(type);
                                      if (ty == nullptr || ty->isVoidTy()) {
                                          _impl->error("Builder::create_phi: invalid type");
                                          return ValueId{};
                                      }
                                      if (!_impl->require_open_block("Builder::create_phi")) {
                                          return ValueId{};
                                      }
                                      auto *phi = _impl->ir->CreatePHI(ty, reserved_incoming,
                                                                       string_ref(name));
                                      return _impl->push_value(phi);
                                  });
}

void Builder::add_phi_incoming(ValueId phi, ValueId value, BlockId pred_block) noexcept {
    guarded_call(_impl->diagnostics, "Builder::add_phi_incoming", [this, phi, value, pred_block] {
        auto *node = llvm::dyn_cast_or_null<llvm::PHINode>(_impl->value(phi));
        auto *incoming = _impl->value(value);
        auto *block = _impl->block(pred_block);
        if (node == nullptr) {
            _impl->error("Builder::add_phi_incoming: the value is not a phi node");
            return;
        }
        if (incoming == nullptr) {
            _impl->error("Builder::add_phi_incoming: invalid incoming value");
            return;
        }
        if (block == nullptr) {
            _impl->error("Builder::add_phi_incoming: invalid predecessor block");
            return;
        }
        if (incoming->getType() != node->getType()) {
            _impl->error("Builder::add_phi_incoming: type mismatch");
            return;
        }
        node->addIncoming(incoming, block);
    });
}

void Builder::attach_loop_unroll_metadata(BlockId latch_block, LoopUnrollHint hint,
                                          uint32_t count) noexcept {
    guarded_call(_impl->diagnostics, "Builder::attach_loop_unroll_metadata",
                 [this, latch_block, hint, count] {
                     auto *block = _impl->block(latch_block);
                     if (block == nullptr) {
                         _impl->error("Builder::attach_loop_unroll_metadata: invalid latch block");
                         return;
                     }
                     auto *terminator = block->getTerminator();
                     if (terminator == nullptr) {
                         _impl->error("Builder::attach_loop_unroll_metadata: the latch block is not terminated");
                         return;
                     }
                     if (hint == LoopUnrollHint::None) {
                         terminator->setMetadata("llvm.loop", nullptr);
                         return;
                     }
                     if (hint == LoopUnrollHint::Count && count == 0u) {
                         _impl->error("Builder::attach_loop_unroll_metadata: an unroll count is required");
                         return;
                     }
                     auto &context = *_impl->context;
                     llvm::SmallVector<llvm::Metadata *, 4> operands;
                     // Operand 0 is the self reference that makes this node a
                     // loop ID (see llvm::Loop::getLoopID and
                     // llvm::LoopUnrollPass::GetUnrollMetadataForLoop).
                     operands.push_back(nullptr);
                     switch (hint) {
                         case LoopUnrollHint::Full:
                             operands.push_back(llvm::MDNode::get(
                                 context, llvm::MDString::get(context, "llvm.loop.unroll.full")));
                             break;
                         case LoopUnrollHint::Disable:
                             operands.push_back(llvm::MDNode::get(
                                 context, llvm::MDString::get(context, "llvm.loop.unroll.disable")));
                             break;
                         case LoopUnrollHint::Count: {
                             llvm::Metadata *count_operands[] = {
                                 llvm::MDString::get(context, "llvm.loop.unroll.count"),
                                 llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                                     llvm::Type::getInt32Ty(context), count))};
                             operands.push_back(llvm::MDNode::get(context, count_operands));
                             break;
                         }
                         case LoopUnrollHint::None: break;
                     }
                     auto *loop_id = llvm::MDNode::get(context, operands);
                     loop_id->replaceOperandWith(0u, loop_id);
                     terminator->setMetadata("llvm.loop", loop_id);
                 });
}

// ===========================================================================
// 4.6 Fast-math & precise control
// ===========================================================================

namespace {

//! Applies fast-math flags to the instructions created inside the scope.
class FastMathScope {

private:
    llvm::IRBuilder<> &_builder;
    llvm::FastMathFlags _saved;

public:
    FastMathScope(llvm::IRBuilder<> &builder, llvm::FastMathFlags flags) noexcept
        : _builder{builder}, _saved{builder.getFastMathFlags()} {
        _builder.SetFastMathFlags(flags);
    }
    ~FastMathScope() noexcept { _builder.SetFastMathFlags(_saved); }
    FastMathScope(const FastMathScope &) = delete;
    FastMathScope &operator=(const FastMathScope &) = delete;
};

}// namespace

void Builder::set_default_fast_math_flags(FastMathFlags flags) noexcept {
    guarded_call(_impl->diagnostics, "Builder::set_default_fast_math_flags", [this, flags] {
        _impl->default_fmf = llvm_fast_math_flags(flags);
        if (_impl->ir != nullptr) { _impl->ir->SetFastMathFlags(_impl->default_fmf); }
    });
}

void Builder::mark_precise(ValueId value) noexcept {
    guarded_call(_impl->diagnostics, "Builder::mark_precise", [this, value] {
        if (!_impl->require_module("Builder::mark_precise")) { return; }
        auto *target = _impl->value(value);
        if (target == nullptr) {
            _impl->error("Builder::mark_precise: invalid value handle");
            return;
        }
        auto *type = target->getType();
        if (type->isVoidTy() || type->isAggregateType()) {
            _impl->error("Builder::mark_precise: unsupported value type");
            return;
        }
        if (!llvm::isa<llvm::Instruction>(target)) {
            // Constants and function arguments cannot be reassociated or
            // contracted, so marking them precise is a mathematical no-op
            // (IRBuilder constant folding can return a ConstantFP for ops like
            // FAdd/FMul on constant operands).
            if (llvm::isa<llvm::Constant>(target) || llvm::isa<llvm::Argument>(target)) {
                return;
            }
            _impl->error("Builder::mark_precise: only instructions can be marked precise");
            return;
        }
        if (!_impl->require_open_block("Builder::mark_precise")) { return; }
        auto *scalar_type = type->getScalarType();
        // Mirrors HLModule::MarkPreciseAttributeOnValWithFunctionCall(): a dummy
        // `dx.attribute.precise.<ty>` call carrying the "dx.precise" metadata on
        // the callee.  DxilPrecisePropagatePass propagates the marker to every
        // dependent instruction and erases the dummy function afterwards.
        llvm::SmallVector<llvm::Type *, 2> parameter_types;
        parameter_types.push_back(scalar_type);
        auto *function_type = llvm::FunctionType::get(
            llvm::Type::getVoidTy(*_impl->context), parameter_types, false);
        std::string name{"dx.attribute.precise."};
        {
            llvm::raw_string_ostream stream{name};
            scalar_type->print(stream);
        }
        llvm::Function *callee = _impl->module->getFunction(name);
        if (callee == nullptr) {
            callee = llvm::Function::Create(function_type, llvm::GlobalValue::ExternalLinkage,
                                            name, _impl->module.get());
        } else if (callee->getFunctionType() != function_type) {
            _impl->error(luisa::format("Builder::mark_precise: the marker function '{}' already exists with a "
                                       "different type",
                                       name.c_str()));
            return;
        }
        if (callee->getMetadata(hlsl::DxilMDHelper::kDxilPreciseAttributeMDName) == nullptr) {
            auto &context = *_impl->context;
            llvm::Metadata *operands[] = {
                llvm::MDString::get(context, hlsl::DxilMDHelper::kDxilPreciseAttributeMDName)};
            callee->setMetadata(hlsl::DxilMDHelper::kDxilPreciseAttributeMDName,
                                llvm::MDNode::get(context, operands));
        }
        callee->addFnAttr(llvm::Attribute::NoUnwind);
        auto *ir = _impl->ir.get();
        if (auto *vector_type = llvm::dyn_cast<llvm::VectorType>(type)) {
            for (auto i = 0u; i < vector_type->getNumElements(); i++) {
                auto *element = ir->CreateExtractElement(
                    target, llvm::ConstantInt::get(llvm::Type::getInt32Ty(*_impl->context), i));
                llvm::Value *args[] = {element};
                ir->CreateCall(callee, args);
            }
        } else {
            llvm::Value *args[] = {target};
            ir->CreateCall(callee, args);
        }
    });
}// ===========================================================================
// 4.6 Core LLVM SSA operations
// ===========================================================================

ValueId Builder::create_alloca(TypeId type, ValueId array_size, uint32_t align,
                               luisa::string_view name) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::create_alloca", ValueId{},
                                  [this, type, array_size, align, name] {
                                      auto *ty = _impl->type(type);
                                      if (ty == nullptr || ty->isVoidTy() || !ty->isSized()) {
                                          _impl->error("Builder::create_alloca: invalid allocated type");
                                          return ValueId{};
                                      }
                                      llvm::Value *count = nullptr;
                                      if (static_cast<bool>(array_size)) {
                                          count = _impl->value(array_size);
                                          if (count == nullptr ||
                                              !count->getType()->isIntegerTy(32u)) {
                                              _impl->error("Builder::create_alloca: the array size must be an i32 "
                                                           "value");
                                              return ValueId{};
                                          }
                                      }
                                      if (!_impl->require_open_block("Builder::create_alloca")) {
                                          return ValueId{};
                                      }
                                      auto *alloca = _impl->ir->CreateAlloca(ty, count, string_ref(name));
                                      if (align > 1u && (align & (align - 1u)) == 0u) {
                                          alloca->setAlignment(align);
                                      }
                                      return _impl->push_value(alloca);
                                  });
}

ValueId Builder::create_load(ValueId ptr, uint32_t align, bool is_volatile,
                             luisa::string_view name) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::create_load", ValueId{},
                                  [this, ptr, align, is_volatile, name] {
                                      auto *pointer = _impl->value(ptr);
                                      if (pointer == nullptr || !pointer->getType()->isPointerTy()) {
                                          _impl->error("Builder::create_load: the operand must be a pointer");
                                          return ValueId{};
                                      }
                                      if (!_impl->require_open_block("Builder::create_load")) {
                                          return ValueId{};
                                      }
                                      auto *load = _impl->ir->CreateLoad(pointer, is_volatile,
                                                                        string_ref(name));
                                      if (align > 1u && (align & (align - 1u)) == 0u) {
                                          load->setAlignment(align);
                                      }
                                      return _impl->push_value(load);
                                  });
}

void Builder::create_store(ValueId val, ValueId ptr, uint32_t align, bool is_volatile) noexcept {
    guarded_call(_impl->diagnostics, "Builder::create_store", [this, val, ptr, align, is_volatile] {
        auto *value = _impl->value(val);
        auto *pointer = _impl->value(ptr);
        if (pointer == nullptr || !pointer->getType()->isPointerTy()) {
            _impl->error("Builder::create_store: the destination must be a pointer");
            return;
        }
        if (value == nullptr) {
            _impl->error("Builder::create_store: invalid value handle");
            return;
        }
        if (value->getType() != pointer->getType()->getPointerElementType()) {
            _impl->error("Builder::create_store: the stored value type does not match the pointer");
            return;
        }
        if (!_impl->require_open_block("Builder::create_store")) { return; }
        auto *store = _impl->ir->CreateStore(value, pointer, is_volatile);
        if (align > 1u && (align & (align - 1u)) == 0u) {
            store->setAlignment(align);
        }
    });
}

ValueId Builder::create_gep(TypeId elem_type, ValueId ptr, luisa::span<const ValueId> indices,
                            bool in_bounds) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::create_gep", ValueId{},
                                  [this, elem_type, ptr, indices, in_bounds] {
                                      auto *pointer = _impl->value(ptr);
                                      if (pointer == nullptr || !pointer->getType()->isPointerTy()) {
                                          _impl->error("Builder::create_gep: the operand must be a pointer");
                                          return ValueId{};
                                      }
                                      auto *source_type = static_cast<bool>(elem_type)
                                                              ? _impl->type(elem_type)
                                                              : pointer->getType()->getPointerElementType();
                                      if (source_type == nullptr) {
                                          _impl->error("Builder::create_gep: invalid element type");
                                          return ValueId{};
                                      }
                                      std::vector<llvm::Value *> llvm_indices;
                                      llvm_indices.reserve(indices.size());
                                      for (auto index : indices) {
                                          auto *value = _impl->value(index);
                                          if (value == nullptr || !value->getType()->isIntegerTy()) {
                                              _impl->error("Builder::create_gep: every index must be an integer");
                                              return ValueId{};
                                          }
                                          llvm_indices.push_back(value);
                                      }
                                      if (!_impl->require_open_block("Builder::create_gep")) {
                                          return ValueId{};
                                      }
                                      auto *gep = in_bounds
                                                      ? _impl->ir->CreateInBoundsGEP(source_type, pointer,
                                                                                     llvm_indices)
                                                      : _impl->ir->CreateGEP(source_type, pointer,
                                                                             llvm_indices);
                                      return _impl->push_value(gep);
                                  });
}

ValueId Builder::create_bin_op(BinaryOp op, ValueId lhs, ValueId rhs, FastMathFlags fmf,
                               luisa::string_view name) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::create_bin_op", ValueId{},
                                  [this, op, lhs, rhs, fmf, name] {
                                      auto *left = _impl->value(lhs);
                                      auto *right = _impl->value(rhs);
                                      if (left == nullptr || right == nullptr) {
                                          _impl->error("Builder::create_bin_op: invalid operand handle");
                                          return ValueId{};
                                      }
                                      if (left->getType() != right->getType()) {
                                          _impl->error("Builder::create_bin_op: operand type mismatch");
                                          return ValueId{};
                                      }
                                      if (!_impl->require_open_block("Builder::create_bin_op")) {
                                          return ValueId{};
                                      }
                                      auto &ir = *_impl->ir;
                                      auto twine = string_ref(name);
                                      auto flags = _impl->disable_math_refactoring
                                                       ? llvm::FastMathFlags{}
                                                       : merge_fast_math_flags(
                                                             _impl->default_fmf,
                                                             llvm_fast_math_flags(fmf));
                                      FastMathScope scope{ir, flags};
                                      llvm::Value *result = nullptr;
                                      switch (op) {
                                          case BinaryOp::Add: result = ir.CreateAdd(left, right, twine); break;
                                          case BinaryOp::Sub: result = ir.CreateSub(left, right, twine); break;
                                          case BinaryOp::Mul: result = ir.CreateMul(left, right, twine); break;
                                          case BinaryOp::UDiv: result = ir.CreateUDiv(left, right, twine); break;
                                          case BinaryOp::SDiv: result = ir.CreateSDiv(left, right, twine); break;
                                          case BinaryOp::URem: result = ir.CreateURem(left, right, twine); break;
                                          case BinaryOp::SRem: result = ir.CreateSRem(left, right, twine); break;
                                          case BinaryOp::Shl: result = ir.CreateShl(left, right, twine); break;
                                          case BinaryOp::LShr: result = ir.CreateLShr(left, right, twine); break;
                                          case BinaryOp::AShr: result = ir.CreateAShr(left, right, twine); break;
                                          case BinaryOp::And: result = ir.CreateAnd(left, right, twine); break;
                                          case BinaryOp::Or: result = ir.CreateOr(left, right, twine); break;
                                          case BinaryOp::Xor: result = ir.CreateXor(left, right, twine); break;
                                          case BinaryOp::FAdd: result = ir.CreateFAdd(left, right, twine); break;
                                          case BinaryOp::FSub: result = ir.CreateFSub(left, right, twine); break;
                                          case BinaryOp::FMul: result = ir.CreateFMul(left, right, twine); break;
                                          case BinaryOp::FDiv: result = ir.CreateFDiv(left, right, twine); break;
                                          case BinaryOp::FRem: result = ir.CreateFRem(left, right, twine); break;
                                          default:
                                              _impl->error("Builder::create_bin_op: unsupported binary "
                                                           "operation");
                                              return ValueId{};
                                      }
                                      return _impl->push_value(result);
                                  });
}

ValueId Builder::create_unary_op(UnaryOp op, ValueId operand, FastMathFlags fmf,
                                 luisa::string_view name) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::create_unary_op", ValueId{},
                                  [this, op, operand, fmf, name] {
                                      auto *value = _impl->value(operand);
                                      if (value == nullptr) {
                                          _impl->error("Builder::create_unary_op: invalid operand handle");
                                          return ValueId{};
                                      }
                                      if (!_impl->require_open_block("Builder::create_unary_op")) {
                                          return ValueId{};
                                      }
                                      auto &ir = *_impl->ir;
                                      auto twine = string_ref(name);
                                      auto flags = _impl->disable_math_refactoring
                                                       ? llvm::FastMathFlags{}
                                                       : merge_fast_math_flags(
                                                             _impl->default_fmf,
                                                             llvm_fast_math_flags(fmf));
                                      FastMathScope scope{ir, flags};
                                      llvm::Value *result = nullptr;
                                      switch (op) {
                                          case UnaryOp::FNeg: result = ir.CreateFNeg(value, twine); break;
                                          case UnaryOp::Neg: result = ir.CreateNeg(value, twine); break;
                                          case UnaryOp::Not: result = ir.CreateNot(value, twine); break;
                                          default:
                                              _impl->error("Builder::create_unary_op: unsupported unary "
                                                           "operation");
                                              return ValueId{};
                                      }
                                      return _impl->push_value(result);
                                  });
}

ValueId Builder::create_cmp(CmpPred pred, ValueId lhs, ValueId rhs,
                            luisa::string_view name) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::create_cmp", ValueId{},
                                  [this, pred, lhs, rhs, name] {
                                      auto *left = _impl->value(lhs);
                                      auto *right = _impl->value(rhs);
                                      if (left == nullptr || right == nullptr) {
                                          _impl->error("Builder::create_cmp: invalid operand handle");
                                          return ValueId{};
                                      }
                                      if (left->getType() != right->getType()) {
                                          _impl->error("Builder::create_cmp: operand type mismatch");
                                          return ValueId{};
                                      }
                                      if (!_impl->require_open_block("Builder::create_cmp")) {
                                          return ValueId{};
                                      }
                                      // luisa::dxil::CmpPred mirrors DXC's predicate ordering, not
                                        // llvm::CmpInst::Predicate, so the two halves have to be
                                        // remapped explicitly (ICMP_EQ == 32, FCMP_OEQ == 1).
                                        if (static_cast<uint32_t>(pred) >
                                            static_cast<uint32_t>(CmpPred::FCmpUNE)) {
                                            _impl->error("Builder::create_cmp: invalid predicate");
                                            return ValueId{};
                                        }
                                        auto predicate =
                                            is_floating_point_cmp(pred)
                                                ? static_cast<llvm::CmpInst::Predicate>(
                                                      static_cast<uint32_t>(llvm::CmpInst::FCMP_OEQ) +
                                                      (static_cast<uint32_t>(pred) -
                                                       static_cast<uint32_t>(CmpPred::FCmpOEQ)))
                                                : static_cast<llvm::CmpInst::Predicate>(
                                                      static_cast<uint32_t>(llvm::CmpInst::ICMP_EQ) +
                                                      static_cast<uint32_t>(pred));
                                      auto *ir = _impl->ir.get();
                                      llvm::Value *result = is_floating_point_cmp(pred)
                                                                ? static_cast<llvm::Value *>(
                                                                      ir->CreateFCmp(predicate, left, right,
                                                                                     string_ref(name)))
                                                                : static_cast<llvm::Value *>(
                                                                      ir->CreateICmp(predicate, left, right,
                                                                                     string_ref(name)));
                                      return _impl->push_value(result);
                                  });
}

ValueId Builder::create_cast(CastOp op, ValueId val, TypeId dest_type,
                             luisa::string_view name) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::create_cast", ValueId{},
                                  [this, op, val, dest_type, name] {
                                      auto *value = _impl->value(val);
                                      auto *destination = _impl->type(dest_type);
                                      if (value == nullptr) {
                                          _impl->error("Builder::create_cast: invalid value handle");
                                          return ValueId{};
                                      }
                                      if (destination == nullptr || destination->isVoidTy()) {
                                          _impl->error("Builder::create_cast: invalid destination type");
                                          return ValueId{};
                                      }
                                      if (!_impl->require_open_block("Builder::create_cast")) {
                                          return ValueId{};
                                      }
                                      auto &ir = *_impl->ir;
                                      auto twine = string_ref(name);
                                      llvm::Value *result = nullptr;
                                      switch (op) {
                                          case CastOp::Trunc: result = ir.CreateTrunc(value, destination, twine); break;
                                          case CastOp::ZExt: result = ir.CreateZExt(value, destination, twine); break;
                                          case CastOp::SExt: result = ir.CreateSExt(value, destination, twine); break;
                                          case CastOp::FPToUI: result = ir.CreateFPToUI(value, destination, twine); break;
                                          case CastOp::FPToSI: result = ir.CreateFPToSI(value, destination, twine); break;
                                          case CastOp::UIToFP: result = ir.CreateUIToFP(value, destination, twine); break;
                                          case CastOp::SIToFP: result = ir.CreateSIToFP(value, destination, twine); break;
                                          case CastOp::FPTrunc: result = ir.CreateFPTrunc(value, destination, twine); break;
                                          case CastOp::FPExt: result = ir.CreateFPExt(value, destination, twine); break;
                                          case CastOp::BitCast: result = ir.CreateBitCast(value, destination, twine); break;
                                          case CastOp::PtrToInt: result = ir.CreatePtrToInt(value, destination, twine); break;
                                          case CastOp::IntToPtr: result = ir.CreateIntToPtr(value, destination, twine); break;
                                          case CastOp::AddrSpaceCast: result = ir.CreateAddrSpaceCast(value, destination, twine); break;
                                          default:
                                              _impl->error("Builder::create_cast: unsupported cast");
                                              return ValueId{};
                                      }
                                      return _impl->push_value(result);
                                  });
}

ValueId Builder::create_select(ValueId cond, ValueId true_val, ValueId false_val,
                               luisa::string_view name) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::create_select", ValueId{},
                                  [this, cond, true_val, false_val, name] {
                                      auto *condition = _impl->value(cond);
                                      auto *on_true = _impl->value(true_val);
                                      auto *on_false = _impl->value(false_val);
                                      if (condition == nullptr || !condition->getType()->isIntegerTy(1u)) {
                                          _impl->error("Builder::create_select: the condition must be an i1 value");
                                          return ValueId{};
                                      }
                                      if (on_true == nullptr || on_false == nullptr ||
                                          on_true->getType() != on_false->getType()) {
                                          _impl->error("Builder::create_select: mismatched select operands");
                                          return ValueId{};
                                      }
                                      if (!_impl->require_open_block("Builder::create_select")) {
                                          return ValueId{};
                                      }
                                      return _impl->push_value(_impl->ir->CreateSelect(
                                          condition, on_true, on_false, string_ref(name)));
                                  });
}

ValueId Builder::create_extract_value(ValueId agg, luisa::span<const uint32_t> indices,
                                      luisa::string_view name) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::create_extract_value", ValueId{},
                                  [this, agg, indices, name] {
                                      auto *aggregate = _impl->value(agg);
                                      if (aggregate == nullptr || !aggregate->getType()->isAggregateType()) {
                                          _impl->error("Builder::create_extract_value: the operand must be an "
                                                       "aggregate");
                                          return ValueId{};
                                      }
                                      if (!_impl->require_open_block("Builder::create_extract_value")) {
                                          return ValueId{};
                                      }
                                      std::vector<unsigned> llvm_indices(indices.begin(), indices.end());
                                      return _impl->push_value(_impl->ir->CreateExtractValue(
                                          aggregate, llvm_indices, string_ref(name)));
                                  });
}

ValueId Builder::create_insert_value(ValueId agg, ValueId val, luisa::span<const uint32_t> indices,
                                     luisa::string_view name) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::create_insert_value", ValueId{},
                                  [this, agg, val, indices, name] {
                                      auto *aggregate = _impl->value(agg);
                                      auto *value = _impl->value(val);
                                      if (aggregate == nullptr || !aggregate->getType()->isAggregateType()) {
                                          _impl->error("Builder::create_insert_value: the operand must be an "
                                                       "aggregate");
                                          return ValueId{};
                                      }
                                      if (value == nullptr) {
                                          _impl->error("Builder::create_insert_value: invalid value handle");
                                          return ValueId{};
                                      }
                                      if (!_impl->require_open_block("Builder::create_insert_value")) {
                                          return ValueId{};
                                      }
                                      std::vector<unsigned> llvm_indices(indices.begin(), indices.end());
                                      return _impl->push_value(_impl->ir->CreateInsertValue(
                                          aggregate, value, llvm_indices, string_ref(name)));
                                  });
}

ValueId Builder::create_extract_element(ValueId vec, ValueId idx, luisa::string_view name) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::create_extract_element", ValueId{},
                                  [this, vec, idx, name] {
                                      auto *vector = _impl->value(vec);
                                      auto *index = _impl->value(idx);
                                      if (vector == nullptr || !vector->getType()->isVectorTy()) {
                                          _impl->error("Builder::create_extract_element: the operand must be a "
                                                       "vector");
                                          return ValueId{};
                                      }
                                      if (index == nullptr || !index->getType()->isIntegerTy(32u)) {
                                          _impl->error("Builder::create_extract_element: the index must be an i32 "
                                                       "value");
                                          return ValueId{};
                                      }
                                      if (!_impl->require_open_block("Builder::create_extract_element")) {
                                          return ValueId{};
                                      }
                                      return _impl->push_value(_impl->ir->CreateExtractElement(
                                          vector, index, string_ref(name)));
                                  });
}

ValueId Builder::create_insert_element(ValueId vec, ValueId val, ValueId idx,
                                       luisa::string_view name) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::create_insert_element", ValueId{},
                                  [this, vec, val, idx, name] {
                                      auto *vector = _impl->value(vec);
                                      auto *value = _impl->value(val);
                                      auto *index = _impl->value(idx);
                                      if (vector == nullptr || !vector->getType()->isVectorTy()) {
                                          _impl->error("Builder::create_insert_element: the operand must be a "
                                                       "vector");
                                          return ValueId{};
                                      }
                                      if (value == nullptr ||
                                          value->getType() != vector->getType()->getVectorElementType()) {
                                          _impl->error("Builder::create_insert_element: element type mismatch");
                                          return ValueId{};
                                      }
                                      if (index == nullptr || !index->getType()->isIntegerTy(32u)) {
                                          _impl->error("Builder::create_insert_element: the index must be an i32 "
                                                       "value");
                                          return ValueId{};
                                      }
                                      if (!_impl->require_open_block("Builder::create_insert_element")) {
                                          return ValueId{};
                                      }
                                      return _impl->push_value(_impl->ir->CreateInsertElement(
                                          vector, value, index, string_ref(name)));
                                  });
}

ValueId Builder::create_call(FunctionId callee, luisa::span<const ValueId> args,
                             luisa::string_view name) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::create_call", ValueId{},
                                  [this, callee, args, name] {
                                      auto *function = _impl->function(callee);
                                      if (function == nullptr) {
                                          _impl->error("Builder::create_call: invalid callee handle");
                                          return ValueId{};
                                      }
                                      auto *function_type = function->getFunctionType();
                                      if (function_type->getNumParams() != args.size()) {
                                          _impl->error(luisa::format(
                                              "Builder::create_call: '{}' expects {} argument(s), got {}",
                                              function->getName().str().c_str(),
                                              function_type->getNumParams(), args.size()));
                                          return ValueId{};
                                      }
                                      std::vector<llvm::Value *> llvm_args;
                                      llvm_args.reserve(args.size());
                                      for (size_t i = 0u; i < args.size(); i++) {
                                          auto *argument = _impl->value(args[i]);
                                          if (argument == nullptr) {
                                              _impl->error(luisa::format(
                                                  "Builder::create_call: invalid argument #{}", i));
                                              return ValueId{};
                                          }
                                          if (argument->getType() != function_type->getParamType(
                                                                          static_cast<unsigned>(i))) {
                                              _impl->error(luisa::format(
                                                  "Builder::create_call: argument #{} has a mismatched type", i));
                                              return ValueId{};
                                          }
                                          llvm_args.push_back(argument);
                                      }
                                      if (!_impl->require_open_block("Builder::create_call")) {
                                          return ValueId{};
                                      }
                                      auto *call = _impl->ir->CreateCall(function, llvm_args,
                                                                        string_ref(name));
                                      return _impl->push_value(call);
                                  });
}

ValueId Builder::create_atomic_rmw(AtomicOp op, ValueId ptr, ValueId val,
                                   AtomicOrdering ord) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::create_atomic_rmw", ValueId{},
                                  [this, op, ptr, val, ord] {
                                      auto *pointer = _impl->value(ptr);
                                      auto *value = _impl->value(val);
                                      if (pointer == nullptr || !pointer->getType()->isPointerTy()) {
                                          _impl->error("Builder::create_atomic_rmw: the destination must be a "
                                                       "pointer");
                                          return ValueId{};
                                      }
                                      if (value == nullptr ||
                                          value->getType() != pointer->getType()->getPointerElementType()) {
                                          _impl->error("Builder::create_atomic_rmw: value type mismatch");
                                          return ValueId{};
                                      }
                                      if (!_impl->require_open_block("Builder::create_atomic_rmw")) {
                                          return ValueId{};
                                      }
                                      return _impl->push_value(_impl->ir->CreateAtomicRMW(
                                          llvm_atomic_bin_op(op), pointer, value,
                                          llvm_atomic_ordering(ord)));
                                  });
}

ValueId Builder::create_atomic_cmp_xchg(ValueId ptr, ValueId cmp, ValueId new_val) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::create_atomic_cmp_xchg", ValueId{},
                                  [this, ptr, cmp, new_val] {
                                      auto *pointer = _impl->value(ptr);
                                      auto *compare = _impl->value(cmp);
                                      auto *replacement = _impl->value(new_val);
                                      if (pointer == nullptr || !pointer->getType()->isPointerTy()) {
                                          _impl->error("Builder::create_atomic_cmp_xchg: the destination must be a "
                                                       "pointer");
                                          return ValueId{};
                                      }
                                      auto *element_type = pointer->getType()->getPointerElementType();
                                      if (compare == nullptr || replacement == nullptr ||
                                          compare->getType() != element_type ||
                                          replacement->getType() != element_type) {
                                          _impl->error("Builder::create_atomic_cmp_xchg: operand type mismatch");
                                          return ValueId{};
                                      }
                                      if (!_impl->require_open_block("Builder::create_atomic_cmp_xchg")) {
                                          return ValueId{};
                                      }
                                      return _impl->push_value(_impl->ir->CreateAtomicCmpXchg(
                                          pointer, compare, replacement,
                                          llvm::AtomicOrdering::Monotonic,
                                          llvm::AtomicOrdering::Monotonic));
                                  });
}// ===========================================================================
// 4.6 Generic DXIL intrinsic call
// ===========================================================================

ValueId Builder::create_dxil_op(DxilOpCode op, TypeId overload_type,
                               luisa::span<const ValueId> args,
                               luisa::string_view name) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::create_dxil_op", ValueId{},
                                  [this, op, overload_type, args, name] {
                                      if (!_impl->require_module("Builder::create_dxil_op")) {
                                          return ValueId{};
                                      }
                                      auto *overload = static_cast<bool>(overload_type)
                                                           ? _impl->type(overload_type)
                                                           : llvm::Type::getVoidTy(*_impl->context);
                                      if (overload == nullptr) {
                                          _impl->error("Builder::create_dxil_op: invalid overload type");
                                          return ValueId{};
                                      }
                                      std::vector<llvm::Value *> llvm_args;
                                      llvm_args.reserve(args.size());
                                      for (auto argument : args) {
                                          auto *value = _impl->value(argument);
                                          if (value == nullptr) {
                                              _impl->error("Builder::create_dxil_op: invalid argument handle");
                                              return ValueId{};
                                          }
                                          llvm_args.push_back(value);
                                      }
                                      auto *call = _impl->emit_dxil_op(dxil_op_code(op), overload,
                                                                       llvm_args,
                                                                       "Builder::create_dxil_op",
                                                                       string_ref(name));
                                      return call == nullptr ? ValueId{} : _impl->push_value(call);
                                  });
}

// ===========================================================================
// 4.6 Ergonomic typed DXIL wrappers
// ===========================================================================


ValueId Builder::create_thread_id(uint32_t component) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::create_thread_id", ValueId{},
                                  [this, component] {
                                      if (!_impl->require_module("Builder::create_thread_id")) {
                                          return ValueId{};
                                      }
                                      if (component > 2u) {
                                          _impl->error("Builder::create_thread_id: the component must be 0, 1 or 2");
                                          return ValueId{};
                                      }
                                      llvm::Value *args[] = {_impl->i32(component)};
                                      auto *call = _impl->emit_dxil_op(
                                          hlsl::OP::OpCode::ThreadId,
                                          llvm::Type::getInt32Ty(*_impl->context), args,
                                          "Builder::create_thread_id", llvm::Twine{"dx.op.threadId"});
                                      return call == nullptr ? ValueId{} : _impl->push_value(call);
                                  });
}

ValueId Builder::create_group_id(uint32_t component) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::create_group_id", ValueId{},
                                  [this, component] {
                                      if (!_impl->require_module("Builder::create_group_id")) {
                                          return ValueId{};
                                      }
                                      if (component > 2u) {
                                          _impl->error("Builder::create_group_id: the component must be 0, 1 or 2");
                                          return ValueId{};
                                      }
                                      llvm::Value *args[] = {_impl->i32(component)};
                                      auto *call = _impl->emit_dxil_op(
                                          hlsl::OP::OpCode::GroupId,
                                          llvm::Type::getInt32Ty(*_impl->context), args,
                                          "Builder::create_group_id", llvm::Twine{"dx.op.groupId"});
                                      return call == nullptr ? ValueId{} : _impl->push_value(call);
                                  });
}

ValueId Builder::create_thread_id_in_group(uint32_t component) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::create_thread_id_in_group", ValueId{},
                                  [this, component] {
                                      if (!_impl->require_module("Builder::create_thread_id_in_group")) {
                                          return ValueId{};
                                      }
                                      if (component > 2u) {
                                          _impl->error("Builder::create_thread_id_in_group: the component must be "
                                                       "0, 1 or 2");
                                          return ValueId{};
                                      }
                                      llvm::Value *args[] = {_impl->i32(component)};
                                      auto *call = _impl->emit_dxil_op(
                                          hlsl::OP::OpCode::ThreadIdInGroup,
                                          llvm::Type::getInt32Ty(*_impl->context), args,
                                          "Builder::create_thread_id_in_group",
                                          llvm::Twine{"dx.op.threadIdInGroup"});
                                      return call == nullptr ? ValueId{} : _impl->push_value(call);
                                  });
}

ValueId Builder::create_flattened_thread_id_in_group() noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::create_flattened_thread_id_in_group",
                                  ValueId{}, [this] {
                                      if (!_impl->require_module(
                                              "Builder::create_flattened_thread_id_in_group")) {
                                          return ValueId{};
                                      }
                                      auto *call = _impl->emit_dxil_op(
                                          hlsl::OP::OpCode::FlattenedThreadIdInGroup,
                                          llvm::Type::getInt32Ty(*_impl->context), {},
                                          "Builder::create_flattened_thread_id_in_group",
                                          llvm::Twine{"dx.op.flattenedThreadIdInGroup"});
                                      return call == nullptr ? ValueId{} : _impl->push_value(call);
                                  });
}

ValueId Builder::create_load_input(uint32_t sig_id, ValueId row_idx, uint8_t col_idx,
                                  ValueId vertex_idx) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::create_load_input", ValueId{},
                                  [this, sig_id, row_idx, col_idx, vertex_idx] {
                                      if (!_impl->require_module("Builder::create_load_input")) {
                                          return ValueId{};
                                      }
                                      auto *signature = _impl->entry_signature("Builder::create_load_input");
                                      if (signature == nullptr) { return ValueId{}; }
                                      const auto &elements = signature->InputSignature.GetElements();
                                      if (sig_id >= elements.size()) {
                                          _impl->error(luisa::format(
                                              "Builder::create_load_input: signature element {} does not exist",
                                              sig_id));
                                          return ValueId{};
                                      }
                                      if (col_idx > 3u) {
                                          _impl->error("Builder::create_load_input: the column index must be in "
                                                       "[0, 3]");
                                          return ValueId{};
                                      }
                                      // LoadInput is overloaded on the element component type.
                                      auto *overload = elements[sig_id]->GetCompType().GetLLVMType(
                                          *_impl->context);
                                      if (overload == nullptr) {
                                          _impl->error("Builder::create_load_input: the signature element has no "
                                                       "component type");
                                          return ValueId{};
                                      }
                                      auto *row = _impl->i32_operand(row_idx, "Builder::create_load_input", "the row index");
                                      if (row == nullptr) { return ValueId{}; }
                                      llvm::Value *vertex = _impl->undef_i32();
                                      if (static_cast<bool>(vertex_idx)) {
                                          vertex = _impl->i32_operand(vertex_idx, "Builder::create_load_input", "the vertex/primitive index");
                                          if (vertex == nullptr) { return ValueId{}; }
                                      }
                                      llvm::Value *args[] = {_impl->i32(sig_id), row,
                                                             _impl->i8(col_idx), vertex};
                                      auto *call = _impl->emit_dxil_op(
                                          hlsl::OP::OpCode::LoadInput, overload, args,
                                          "Builder::create_load_input", llvm::Twine{"dx.op.loadInput"});
                                      return call == nullptr ? ValueId{} : _impl->push_value(call);
                                  });
}

void Builder::create_store_output(uint32_t sig_id, ValueId row_idx, uint8_t col_idx,
                                  ValueId value) noexcept {
    guarded_call(_impl->diagnostics, "Builder::create_store_output",
                 [this, sig_id, row_idx, col_idx, value] {
                     if (!_impl->require_module("Builder::create_store_output")) { return; }
                     auto *signature = _impl->entry_signature("Builder::create_store_output");
                     if (signature == nullptr) { return; }
                     const auto &elements = signature->OutputSignature.GetElements();
                     if (sig_id >= elements.size()) {
                         _impl->error(luisa::format(
                             "Builder::create_store_output: signature element {} does not exist", sig_id));
                         return;
                     }
                     if (col_idx > 3u) {
                         _impl->error("Builder::create_store_output: the column index must be in [0, 3]");
                         return;
                     }
                     auto *row = _impl->i32_operand(row_idx, "Builder::create_store_output", "the row index");
                     if (row == nullptr) { return; }
                     auto *stored = _impl->value(value);
                     if (stored == nullptr) {
                         _impl->error("Builder::create_store_output: invalid value handle");
                         return;
                     }
                     if (stored->getType()->isVoidTy() || stored->getType()->isAggregateType()) {
                         _impl->error("Builder::create_store_output: unsupported value type");
                         return;
                     }
                     llvm::Value *args[] = {_impl->i32(sig_id), row, _impl->i8(col_idx), stored};
                     (void)_impl->emit_dxil_op(hlsl::OP::OpCode::StoreOutput,
                                               stored->getType(), args,
                                               "Builder::create_store_output",
                                               llvm::Twine{"dx.op.storeOutput"});
                 });
}

ValueId Builder::create_cbuffer_load_legacy(ValueId handle, ValueId reg_index,
                                            TypeId overload_type) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::create_cbuffer_load_legacy", ValueId{},
                                  [this, handle, reg_index, overload_type] {
                                      if (!_impl->require_module("Builder::create_cbuffer_load_legacy")) {
                                          return ValueId{};
                                      }
                                      auto *resource_handle = _impl->value(handle);
                                      if (resource_handle == nullptr) {
                                          _impl->error("Builder::create_cbuffer_load_legacy: invalid handle");
                                          return ValueId{};
                                      }
                                      auto *reg = _impl->i32_operand(reg_index, "Builder::create_cbuffer_load_legacy", "the register index");
                                      if (reg == nullptr) { return ValueId{}; }
                                      auto *overload = _impl->type(overload_type);
                                      if (overload == nullptr) {
                                          _impl->error("Builder::create_cbuffer_load_legacy: invalid overload type");
                                          return ValueId{};
                                      }
                                      llvm::Value *args[] = {resource_handle, reg};
                                      auto *call = _impl->emit_dxil_op(
                                          hlsl::OP::OpCode::CBufferLoadLegacy, overload, args,
                                          "Builder::create_cbuffer_load_legacy",
                                          llvm::Twine{"dx.op.cbufferLoadLegacy"});
                                      return call == nullptr ? ValueId{} : _impl->push_value(call);
                                  });
}

ValueId Builder::create_buffer_load(ValueId handle, ValueId index, ValueId element_offset,
                                   TypeId overload_type) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::create_buffer_load", ValueId{},
                                  [this, handle, index, element_offset, overload_type] {
                                      if (!_impl->require_module("Builder::create_buffer_load")) {
                                          return ValueId{};
                                      }
                                      auto *resource_handle = _impl->value(handle);
                                      if (resource_handle == nullptr) {
                                          _impl->error("Builder::create_buffer_load: invalid handle");
                                          return ValueId{};
                                      }
                                      auto *buffer_index = _impl->i32_operand(index, "Builder::create_buffer_load", "the element index");
                                      if (buffer_index == nullptr) { return ValueId{}; }
                                      llvm::Value *offset = _impl->undef_i32();
                                      if (static_cast<bool>(element_offset)) {
                                          offset = _impl->i32_operand(element_offset, "Builder::create_buffer_load", "the element offset");
                                          if (offset == nullptr) { return ValueId{}; }
                                      }
                                      auto *overload = _impl->type(overload_type);
                                      if (overload == nullptr) {
                                          _impl->error("Builder::create_buffer_load: invalid overload type");
                                          return ValueId{};
                                      }
                                      llvm::Value *args[] = {resource_handle, buffer_index, offset};
                                      auto *call = _impl->emit_dxil_op(
                                          hlsl::OP::OpCode::BufferLoad, overload, args,
                                          "Builder::create_buffer_load", llvm::Twine{"dx.op.bufferLoad"});
                                      return call == nullptr ? ValueId{} : _impl->push_value(call);
                                  });
}

void Builder::create_buffer_store(ValueId handle, ValueId index, ValueId element_offset,
                                  std::array<ValueId, 4u> values, uint8_t write_mask,
                                  TypeId overload_type) noexcept {
    guarded_call(_impl->diagnostics, "Builder::create_buffer_store",
                 [this, handle, index, element_offset, values, write_mask, overload_type] {
                     if (!_impl->require_module("Builder::create_buffer_store")) { return; }
                     auto *resource_handle = _impl->value(handle);
                     if (resource_handle == nullptr) {
                         _impl->error("Builder::create_buffer_store: invalid handle");
                         return;
                     }
                     auto *buffer_index = _impl->i32_operand(index, "Builder::create_buffer_store", "the element index");
                     if (buffer_index == nullptr) { return; }
                     llvm::Value *offset = _impl->undef_i32();
                     if (static_cast<bool>(element_offset)) {
                         offset = _impl->i32_operand(element_offset, "Builder::create_buffer_store", "the element offset");
                         if (offset == nullptr) { return; }
                     }
                     auto *overload = _impl->type(overload_type);
                     if (overload == nullptr) {
                         _impl->error("Builder::create_buffer_store: invalid overload type");
                         return;
                     }
                     llvm::Value *operands[4];
                     for (auto i = 0u; i < 4u; i++) {
                         auto *operand = static_cast<bool>(values[i]) ? _impl->value(values[i]) : nullptr;
                         operands[i] = operand == nullptr ? static_cast<llvm::Value *>(
                                                              llvm::UndefValue::get(overload))
                                                          : operand;
                     }
                     llvm::Value *args[] = {resource_handle, buffer_index, offset,
                                            operands[0], operands[1], operands[2], operands[3],
                                            _impl->i8(write_mask)};
                     (void)_impl->emit_dxil_op(hlsl::OP::OpCode::BufferStore, overload, args,
                                               "Builder::create_buffer_store",
                                               llvm::Twine{"dx.op.bufferStore"});
                 });
}

ValueId Builder::create_raw_buffer_load(ValueId handle, ValueId index, ValueId element_offset,
                                       uint8_t mask, uint32_t alignment,
                                       TypeId overload_type) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::create_raw_buffer_load", ValueId{},
                                  [this, handle, index, element_offset, mask, alignment, overload_type] {
                                      if (!_impl->require_module("Builder::create_raw_buffer_load")) {
                                          return ValueId{};
                                      }
                                      auto *resource_handle = _impl->value(handle);
                                      if (resource_handle == nullptr) {
                                          _impl->error("Builder::create_raw_buffer_load: invalid handle");
                                          return ValueId{};
                                      }
                                      auto *buffer_index = _impl->i32_operand(index, "Builder::create_raw_buffer_load", "the byte index");
                                      if (buffer_index == nullptr) { return ValueId{}; }
                                      llvm::Value *offset = _impl->undef_i32();
                                      if (static_cast<bool>(element_offset)) {
                                          offset = _impl->i32_operand(element_offset, "Builder::create_raw_buffer_load", "the element offset");
                                          if (offset == nullptr) { return ValueId{}; }
                                      }
                                      auto *overload = _impl->type(overload_type);
                                      if (overload == nullptr) {
                                          _impl->error("Builder::create_raw_buffer_load: invalid overload type");
                                          return ValueId{};
                                      }
                                      llvm::Value *args[] = {resource_handle, buffer_index, offset,
                                                             _impl->i8(mask), _impl->i32(alignment)};
                                      auto *call = _impl->emit_dxil_op(
                                          hlsl::OP::OpCode::RawBufferLoad, overload, args,
                                          "Builder::create_raw_buffer_load",
                                          llvm::Twine{"dx.op.rawBufferLoad"});
                                      return call == nullptr ? ValueId{} : _impl->push_value(call);
                                  });
}

void Builder::create_raw_buffer_store(ValueId handle, ValueId index, ValueId element_offset,
                                     std::array<ValueId, 4u> values, uint8_t mask,
                                     uint32_t alignment, TypeId overload_type) noexcept {
    guarded_call(_impl->diagnostics, "Builder::create_raw_buffer_store",
                 [this, handle, index, element_offset, values, mask, alignment, overload_type] {
                     if (!_impl->require_module("Builder::create_raw_buffer_store")) { return; }
                     auto *resource_handle = _impl->value(handle);
                     if (resource_handle == nullptr) {
                         _impl->error("Builder::create_raw_buffer_store: invalid handle");
                         return;
                     }
                     auto *buffer_index = _impl->i32_operand(index, "Builder::create_raw_buffer_store", "the byte index");
                     if (buffer_index == nullptr) { return; }
                     llvm::Value *offset = _impl->undef_i32();
                     if (static_cast<bool>(element_offset)) {
                         offset = _impl->i32_operand(element_offset, "Builder::create_raw_buffer_store", "the element offset");
                         if (offset == nullptr) { return; }
                     }
                     auto *overload = _impl->type(overload_type);
                     if (overload == nullptr) {
                         _impl->error("Builder::create_raw_buffer_store: invalid overload type");
                         return;
                     }
                     llvm::Value *operands[4];
                     for (auto i = 0u; i < 4u; i++) {
                         auto *operand = static_cast<bool>(values[i]) ? _impl->value(values[i]) : nullptr;
                         operands[i] = operand == nullptr ? static_cast<llvm::Value *>(
                                                              llvm::UndefValue::get(overload))
                                                          : operand;
                     }
                     llvm::Value *args[] = {resource_handle, buffer_index, offset,
                                            operands[0], operands[1], operands[2], operands[3],
                                            _impl->i8(mask), _impl->i32(alignment)};
                     (void)_impl->emit_dxil_op(hlsl::OP::OpCode::RawBufferStore, overload, args,
                                               "Builder::create_raw_buffer_store",
                                               llvm::Twine{"dx.op.rawBufferStore"});
                 });
}

ValueId Builder::create_texture_load(ValueId handle, ValueId mip_or_sample,
                                    std::array<ValueId, 3u> coord,
                                    std::array<ValueId, 3u> offset,
                                    TypeId overload_type) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::create_texture_load", ValueId{},
                                  [this, handle, mip_or_sample, coord, offset, overload_type] {
                                      if (!_impl->require_module("Builder::create_texture_load")) {
                                          return ValueId{};
                                      }
                                      auto *resource_handle = _impl->value(handle);
                                      if (resource_handle == nullptr) {
                                          _impl->error("Builder::create_texture_load: invalid handle");
                                          return ValueId{};
                                      }
                                      auto *mip = _impl->i32_operand(mip_or_sample, "Builder::create_texture_load", "the mip level / sample count");
                                      if (mip == nullptr) { return ValueId{}; }
                                      llvm::Value *coordinates[3];
                                      for (auto i = 0u; i < 3u; i++) {
                                          coordinates[i] = _impl->undef_i32();
                                          if (static_cast<bool>(coord[i])) {
                                              coordinates[i] = _impl->i32_operand(coord[i], "Builder::create_texture_load", "every coordinate");
                                              if (coordinates[i] == nullptr) { return ValueId{}; }
                                          }
                                      }
                                      llvm::Value *offsets[3];
                                      for (auto i = 0u; i < 3u; i++) {
                                          offsets[i] = _impl->undef_i32();
                                          if (static_cast<bool>(offset[i])) {
                                              offsets[i] = _impl->i32_operand(offset[i], "Builder::create_texture_load", "every offset");
                                              if (offsets[i] == nullptr) { return ValueId{}; }
                                          }
                                      }
                                      auto *overload = _impl->type(overload_type);
                                      if (overload == nullptr) {
                                          _impl->error("Builder::create_texture_load: invalid overload type");
                                          return ValueId{};
                                      }
                                      llvm::Value *args[] = {resource_handle, mip,
                                                             coordinates[0], coordinates[1],
                                                             coordinates[2],
                                                             offsets[0], offsets[1], offsets[2]};
                                      auto *call = _impl->emit_dxil_op(
                                          hlsl::OP::OpCode::TextureLoad, overload, args,
                                          "Builder::create_texture_load",
                                          llvm::Twine{"dx.op.textureLoad"});
                                      return call == nullptr ? ValueId{} : _impl->push_value(call);
                                  });
}

void Builder::create_texture_store(ValueId handle, std::array<ValueId, 3u> coord,
                                  std::array<ValueId, 4u> values, uint8_t mask,
                                  TypeId overload_type) noexcept {
    guarded_call(_impl->diagnostics, "Builder::create_texture_store",
                 [this, handle, coord, values, mask, overload_type] {
                     if (!_impl->require_module("Builder::create_texture_store")) { return; }
                     auto *resource_handle = _impl->value(handle);
                     if (resource_handle == nullptr) {
                         _impl->error("Builder::create_texture_store: invalid handle");
                         return;
                     }
                     llvm::Value *coordinates[3];
                     for (auto i = 0u; i < 3u; i++) {
                         coordinates[i] = _impl->undef_i32();
                         if (static_cast<bool>(coord[i])) {
                             coordinates[i] = _impl->i32_operand(coord[i], "Builder::create_texture_store", "every coordinate");
                             if (coordinates[i] == nullptr) { return; }
                         }
                     }
                     auto *overload = _impl->type(overload_type);
                     if (overload == nullptr) {
                         _impl->error("Builder::create_texture_store: invalid overload type");
                         return;
                     }
                     llvm::Value *operands[4];
                     for (auto i = 0u; i < 4u; i++) {
                         auto *operand = static_cast<bool>(values[i]) ? _impl->value(values[i]) : nullptr;
                         operands[i] = operand == nullptr ? static_cast<llvm::Value *>(
                                                              llvm::UndefValue::get(overload))
                                                          : operand;
                     }
                     llvm::Value *args[] = {resource_handle, coordinates[0], coordinates[1],
                                            coordinates[2], operands[0], operands[1], operands[2],
                                            operands[3], _impl->i8(mask)};
                     (void)_impl->emit_dxil_op(hlsl::OP::OpCode::TextureStore, overload, args,
                                               "Builder::create_texture_store",
                                               llvm::Twine{"dx.op.textureStore"});
                 });
}

ValueId Builder::create_texture_sample(DxilOpCode sample_op, ValueId tex_handle,
                                      ValueId samp_handle, const TextureSampleArgs &args,
                                      TypeId overload_type) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::create_texture_sample", ValueId{},
                                  [this, sample_op, tex_handle, samp_handle, &args, overload_type] {
                                      if (!_impl->require_module("Builder::create_texture_sample")) {
                                          return ValueId{};
                                      }
                                      auto *texture = _impl->value(tex_handle);
                                      auto *sampler = _impl->value(samp_handle);
                                      if (texture == nullptr || sampler == nullptr) {
                                          _impl->error("Builder::create_texture_sample: invalid texture or sampler "
                                                       "handle");
                                          return ValueId{};
                                      }
                                      auto *overload = _impl->type(overload_type);
                                      if (overload == nullptr) {
                                          _impl->error("Builder::create_texture_sample: invalid overload type");
                                          return ValueId{};
                                      }
                                      auto op = dxil_op_code(sample_op);
                                      if (op != hlsl::OP::OpCode::Sample &&
                                          op != hlsl::OP::OpCode::SampleBias &&
                                          op != hlsl::OP::OpCode::SampleLevel &&
                                          op != hlsl::OP::OpCode::SampleGrad &&
                                          op != hlsl::OP::OpCode::SampleCmp &&
                                          op != hlsl::OP::OpCode::SampleCmpLevelZero &&
                                          op != hlsl::OP::OpCode::SampleCmpLevel) {
                                          _impl->error("Builder::create_texture_sample: unsupported sampling "
                                                       "operation");
                                          return ValueId{};
                                      }
                                      // Optional operand: `undef` when the caller leaves it out.
                                      auto operand = [&](ValueId id) noexcept -> llvm::Value * {
                                          if (!static_cast<bool>(id)) { return _impl->undef_i32(); }
                                          return _impl->value(id);
                                      };
                                      auto f32_operand = [&](ValueId id) noexcept -> llvm::Value * {
                                          if (!static_cast<bool>(id)) {
                                              // DXIL still requires the operand slot: use `undef` of the
                                              // component type instead of dropping the argument.
                                              return llvm::UndefValue::get(
                                                  llvm::Type::getFloatTy(*_impl->context));
                                          }
                                          auto *value = _impl->value(id);
                                          if (value == nullptr || !value->getType()->isFloatingPointTy()) {
                                              return nullptr;
                                          }
                                          return value;
                                      };
                                      llvm::SmallVector<llvm::Value *, 20> operands;
                                      operands.push_back(texture);
                                      operands.push_back(sampler);
                                      for (auto i = 0u; i < 4u; i++) {
                                          auto *coordinate = f32_operand(args.coord[i]);
                                          if (coordinate == nullptr) {
                                              _impl->error("Builder::create_texture_sample: every coordinate must "
                                                           "be a floating point value");
                                              return ValueId{};
                                          }
                                          operands.push_back(coordinate);
                                      }
                                      for (auto i = 0u; i < 3u; i++) {
                                          auto *offset = operand(args.offset[i]);
                                          if (offset == nullptr || !offset->getType()->isIntegerTy(32u)) {
                                              _impl->error("Builder::create_texture_sample: every offset must be "
                                                           "an i32 value");
                                              return ValueId{};
                                          }
                                          operands.push_back(offset);
                                      }
                                      // Tail operands follow the exact per-opcode order of
                                      // dx.types/DxilInstructions.h.
                                      switch (op) {
                                          case hlsl::OP::OpCode::Sample:
                                              operands.push_back(f32_operand(args.clamp));
                                              break;
                                          case hlsl::OP::OpCode::SampleBias:
                                              operands.push_back(f32_operand(args.lod_or_bias));
                                              operands.push_back(f32_operand(args.clamp));
                                              break;
                                          case hlsl::OP::OpCode::SampleLevel:
                                              operands.push_back(f32_operand(args.lod_or_bias));
                                              break;
                                          case hlsl::OP::OpCode::SampleGrad:
                                              for (auto i = 0u; i < 3u; i++) {
                                                  operands.push_back(f32_operand(args.ddx[i]));
                                              }
                                              for (auto i = 0u; i < 3u; i++) {
                                                  operands.push_back(f32_operand(args.ddy[i]));
                                              }
                                              operands.push_back(f32_operand(args.clamp));
                                              break;
                                          case hlsl::OP::OpCode::SampleCmp:
                                              operands.push_back(f32_operand(args.compare_val));
                                              operands.push_back(f32_operand(args.clamp));
                                              break;
                                          case hlsl::OP::OpCode::SampleCmpLevelZero:
                                              operands.push_back(f32_operand(args.compare_val));
                                              break;
                                          case hlsl::OP::OpCode::SampleCmpLevel:
                                              operands.push_back(f32_operand(args.compare_val));
                                              operands.push_back(f32_operand(args.lod_or_bias));
                                              break;
                                          default: break;
                                      }
                                      for (auto *operand_value : operands) {
                                          if (operand_value == nullptr) {
                                              _impl->error("Builder::create_texture_sample: missing or mistyped "
                                                           "operand");
                                              return ValueId{};
                                          }
                                      }
                                      auto *call = _impl->emit_dxil_op(
                                          op, overload,
                                          llvm::ArrayRef<llvm::Value *>{operands.data(), operands.size()},
                                          "Builder::create_texture_sample",
                                          llvm::Twine{"dx.op.sample"});
                                      return call == nullptr ? ValueId{} : _impl->push_value(call);
                                  });
}

ValueId Builder::create_atomic_bin_op(ValueId handle, AtomicOp op,
                                     std::array<ValueId, 3u> coord, ValueId value) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::create_atomic_bin_op", ValueId{},
                                  [this, handle, op, coord, value] {
                                      if (!_impl->require_module("Builder::create_atomic_bin_op")) {
                                          return ValueId{};
                                      }
                                      auto *resource_handle = _impl->value(handle);
                                      if (resource_handle == nullptr) {
                                          _impl->error("Builder::create_atomic_bin_op: invalid handle");
                                          return ValueId{};
                                      }
                                      auto *operand = _impl->value(value);
                                      if (operand == nullptr ||
                                          !(operand->getType()->isIntegerTy() ||
                                            operand->getType()->isFloatingPointTy())) {
                                          _impl->error("Builder::create_atomic_bin_op: the value must be an integer "
                                                       "or floating point value");
                                          return ValueId{};
                                      }
                                      llvm::Value *coordinates[3];
                                      for (auto i = 0u; i < 3u; i++) {
                                          coordinates[i] = _impl->undef_i32();
                                          if (static_cast<bool>(coord[i])) {
                                              coordinates[i] = _impl->i32_operand(coord[i], "Builder::create_atomic_bin_op", "every coordinate");
                                              if (coordinates[i] == nullptr) { return ValueId{}; }
                                          }
                                      }
                                      llvm::Value *args[] = {resource_handle,
                                                             _impl->i32(static_cast<uint32_t>(op)),
                                                             coordinates[0], coordinates[1],
                                                             coordinates[2], operand};
                                      auto *call = _impl->emit_dxil_op(
                                          hlsl::OP::OpCode::AtomicBinOp, operand->getType(), args,
                                          "Builder::create_atomic_bin_op",
                                          llvm::Twine{"dx.op.atomicBinOp"});
                                      return call == nullptr ? ValueId{} : _impl->push_value(call);
                                  });
}

ValueId Builder::create_atomic_compare_exchange(ValueId handle, std::array<ValueId, 3u> coord,
                                                ValueId cmp, ValueId new_val) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics,
                                  "Builder::create_atomic_compare_exchange", ValueId{},
                                  [this, handle, coord, cmp, new_val] {
                                      if (!_impl->require_module(
                                              "Builder::create_atomic_compare_exchange")) {
                                          return ValueId{};
                                      }
                                      auto *resource_handle = _impl->value(handle);
                                      if (resource_handle == nullptr) {
                                          _impl->error("Builder::create_atomic_compare_exchange: invalid handle");
                                          return ValueId{};
                                      }
                                      auto *compare = _impl->value(cmp);
                                      auto *replacement = _impl->value(new_val);
                                      if (compare == nullptr || replacement == nullptr ||
                                          compare->getType() != replacement->getType() ||
                                          !(compare->getType()->isIntegerTy() ||
                                            compare->getType()->isFloatingPointTy())) {
                                          _impl->error("Builder::create_atomic_compare_exchange: mismatched "
                                                       "operands");
                                          return ValueId{};
                                      }
                                      llvm::Value *coordinates[3];
                                      for (auto i = 0u; i < 3u; i++) {
                                          coordinates[i] = _impl->undef_i32();
                                          if (static_cast<bool>(coord[i])) {
                                              coordinates[i] = _impl->i32_operand(coord[i], "Builder::create_atomic_compare_exchange", "every coordinate");
                                              if (coordinates[i] == nullptr) { return ValueId{}; }
                                          }
                                      }
                                      llvm::Value *args[] = {resource_handle, coordinates[0],
                                                             coordinates[1], coordinates[2],
                                                             compare, replacement};
                                      auto *call = _impl->emit_dxil_op(
                                          hlsl::OP::OpCode::AtomicCompareExchange,
                                          compare->getType(), args,
                                          "Builder::create_atomic_compare_exchange",
                                          llvm::Twine{"dx.op.atomicCompareExchange"});
                                      return call == nullptr ? ValueId{} : _impl->push_value(call);
                                  });
}

void Builder::create_barrier(BarrierMode mode) noexcept {
    guarded_call(_impl->diagnostics, "Builder::create_barrier", [this, mode] {
        if (!_impl->require_module("Builder::create_barrier")) { return; }
        auto mode_bits = static_cast<uint32_t>(mode);
        if (mode_bits == 0u ||
            (mode_bits & ~(static_cast<uint32_t>(BarrierMode::SyncThreadGroup) |
                           static_cast<uint32_t>(BarrierMode::UAVFenceGlobal) |
                           static_cast<uint32_t>(BarrierMode::UAVFenceThreadGroup) |
                           static_cast<uint32_t>(BarrierMode::TGSMFence))) != 0u) {
            _impl->error("Builder::create_barrier: invalid barrier mode");
            return;
        }
        llvm::Value *args[] = {_impl->i32(mode_bits)};
        (void)_impl->emit_dxil_op(hlsl::OP::OpCode::Barrier,
                                  llvm::Type::getVoidTy(*_impl->context), args,
                                  "Builder::create_barrier", llvm::Twine{"dx.op.barrier"});
    });
}

ValueId Builder::create_wave_op(DxilOpCode wave_op, TypeId overload_type,
                               luisa::span<const ValueId> args) noexcept {
    return guarded_value<ValueId>(_impl->diagnostics, "Builder::create_wave_op", ValueId{},
                                  [this, wave_op, overload_type, args] {
                                      if (!_impl->require_module("Builder::create_wave_op")) {
                                          return ValueId{};
                                      }
                                      auto op = dxil_op_code(wave_op);
                                      if (!hlsl::OP::IsDxilOpWave(op)) {
                                          _impl->error("Builder::create_wave_op: the opcode is not a wave "
                                                       "operation");
                                          return ValueId{};
                                      }
                                      auto *overload = static_cast<bool>(overload_type)
                                                           ? _impl->type(overload_type)
                                                           : llvm::Type::getVoidTy(*_impl->context);
                                      if (overload == nullptr) {
                                          _impl->error("Builder::create_wave_op: invalid overload type");
                                          return ValueId{};
                                      }
                                      std::vector<llvm::Value *> llvm_args;
                                      llvm_args.reserve(args.size());
                                      for (auto argument : args) {
                                          auto *value = _impl->value(argument);
                                          if (value == nullptr) {
                                              _impl->error("Builder::create_wave_op: invalid argument handle");
                                              return ValueId{};
                                          }
                                          llvm_args.push_back(value);
                                      }
                                      auto *call = _impl->emit_dxil_op(op, overload, llvm_args,
                                                                       "Builder::create_wave_op",
                                                                       llvm::Twine{"dx.op.waveOp"});
                                      return call == nullptr ? ValueId{} : _impl->push_value(call);
                                  });
}// ===========================================================================
// 4.7 Compilation, validation & disassembly
// ===========================================================================

BuildResult Builder::build(const BuildOptions &options) noexcept {
    BuildResult result;
    luisa::Clock clock;
    if (_impl == nullptr) {
        diag_error(result.diagnostics, "Builder::build: the builder has been moved from");
        result.elapsed_ms = clock.toc();
        return result;
    }
    // Builder-time diagnostics are reported even if the pipeline never runs.
    result.diagnostics = _impl->diagnostics;
    auto finish = [&](bool ok) noexcept {
        result.elapsed_ms = clock.toc();
        result.succeeded = ok && !result.diagnostics.has_errors() && !result.container_bytes.empty();
        return result;
    };
    if (_impl->built) {
        diag_error(result.diagnostics,
                   "Builder::build: the module has already been built; a builder instance can only "
                   "be compiled once");
        result.elapsed_ms = clock.toc();
        return result;
    }
    _impl->built = true;
    if (!_impl->require_module("Builder::build")) { return finish(false); }
    if (result.diagnostics.has_errors()) { return finish(false); }
    auto *dm = _impl->dxil;
    // Guard the structural preconditions that would make
    // DxilModule::EmitDxilMetadata() emit malformed metadata.
    if (_impl->is_library()) {
        if (_impl->library_entries.empty()) {
            diag_error(result.diagnostics,
                       "Builder::build: a library profile needs at least one exported entry point");
            return finish(false);
        }
    } else {
        if (dm->GetEntryFunction() == nullptr) {
            diag_error(result.diagnostics,
                       "Builder::build: no entry function has been set (call set_entry_function)");
            return finish(false);
        }
        if (dm->GetEntryFunctionName().empty()) {
            diag_error(result.diagnostics,
                       "Builder::build: the entry function has no export name");
            return finish(false);
        }
        if (!_impl->signatures_packed) {
            const auto &input_signature = dm->GetInputSignature();
            const auto &output_signature = dm->GetOutputSignature();
            const auto &patch_signature = dm->GetPatchConstOrPrimSignature();
            if (!input_signature.GetElements().empty() ||
                !output_signature.GetElements().empty() ||
                !patch_signature.GetElements().empty()) {
                diag_warning(result.diagnostics,
                             "Builder::build: I/O signature elements were declared but not packed; call "
                             "pack_signatures() before build() to allocate their registers");
            }
        }
    }
    detail::ScopedThreadMalloc thread_malloc;
    ensure_thread_file_system();
    auto ok = guarded_value<bool>(result.diagnostics, "Builder::build", false, [&] {
        // `llvm.used` must exist before the passes run: it pins the resource and
        // groupshared symbols that would otherwise be removed as dead globals.
        dm->EmitLLVMUsed();
        if (options.collect_cost_metrics) {
            result.pre_opt_cost = detail::analyze_dxil_llvm_module_cost(*_impl->module, options.cost_options);
        }
        if (!detail::run_dxil_low_level_pipeline(*_impl->module, options, result.diagnostics)) {
            return false;
        }
        if (options.collect_cost_metrics) {
            result.post_opt_cost = detail::analyze_dxil_llvm_module_cost(*_impl->module, options.cost_options);
        }
        if (!detail::serialize_and_validate_container(*_impl->module, *dm, options, result)) {
            return false;
        }
        if (options.collect_cost_metrics) {
            result.post_opt_cost.binary_bytes = result.container_bytes.size();
        }
        return true;
    });
    return finish(ok);
}

luisa::string Builder::dump_pre_opt_ir() const noexcept {
    if (_impl == nullptr || _impl->module == nullptr) { return {}; }
    return guarded_value<luisa::string>(_impl->diagnostics, "Builder::dump_pre_opt_ir", luisa::string{},
                                        [this] {
                                            std::string text;
                                            {
                                                llvm::raw_string_ostream stream{text};
                                                _impl->module->print(stream, nullptr);
                                            }
                                            return luisa::string{text.data(), text.size()};
                                        });
}

ValidationResult Builder::validate(luisa::span<const std::byte> container_bytes,
                                   bool update_hash_in_place) noexcept {
    detail::ScopedThreadMalloc thread_malloc;
    ensure_thread_file_system();
    return detail::validate_dxil_container_bytes(container_bytes, update_hash_in_place);
}

luisa::vector<std::byte> Builder::sign_retail_hash(luisa::span<const std::byte> container_bytes) noexcept {
    detail::ScopedThreadMalloc thread_malloc;
    ensure_thread_file_system();
    return detail::sign_dxil_container_retail_hash(container_bytes);
}

DisassembleResult Builder::disassemble(luisa::span<const std::byte> container_or_bitcode_bytes) noexcept {
    detail::ScopedThreadMalloc thread_malloc;
    ensure_thread_file_system();
    return detail::disassemble_dxil_bytes(container_or_bitcode_bytes);
}

DxilCostResult Builder::analyze_cost(luisa::span<const std::byte> container_or_bitcode_bytes,
                                     const DxilCostOptions &options) noexcept {
    detail::ScopedThreadMalloc thread_malloc;
    ensure_thread_file_system();
    return detail::analyze_dxil_bytes_cost(container_or_bitcode_bytes, options);
}

// ===========================================================================
// RAII structured control flow
// ===========================================================================

Builder::If::If(Builder &builder, ValueId condition) noexcept : _builder{&builder} {
    _ended = false;
    if (builder._impl == nullptr) {
        _ended = true;
        return;
    }
    guarded_call(builder._impl->diagnostics, "Builder::If::If", [this, &builder, condition] {
        auto &impl = *builder._impl;
        auto *condition_value = impl.value(condition);
        if (condition_value == nullptr || !condition_value->getType()->isIntegerTy(1u)) {
            impl.error("Builder::If: the condition must be an i1 value");
            _ended = true;
            return;
        }
        if (!impl.require_open_block("Builder::If")) {
            _ended = true;
            return;
        }
        _condition_block = impl.current_block_id;
        auto *function = impl.current_block->getParent();
        auto *then_block = llvm::BasicBlock::Create(*impl.context, "if.then", function);
        auto *else_block = llvm::BasicBlock::Create(*impl.context, "if.else", function);
        auto *merge_block = llvm::BasicBlock::Create(*impl.context, "if.end", function);
        _then_block = BlockId{impl.blocks.push(then_block)};
        _else_block = BlockId{impl.blocks.push(else_block)};
        _merge_block = BlockId{impl.blocks.push(merge_block)};
        impl.ir->CreateCondBr(condition_value, then_block, else_block);
        impl.set_build_point(then_block, _then_block);
    });
}

Builder::If::If(Builder &builder, ValueId condition, BlockId then_block,
                BlockId else_block, BlockId merge_block) noexcept
    : _builder{&builder} {
    _ended = false;
    if (builder._impl == nullptr) {
        _ended = true;
        return;
    }
    guarded_call(builder._impl->diagnostics, "Builder::If::If", [this, &builder, condition,
                                                                then_block, else_block, merge_block] {
        auto &impl = *builder._impl;
        auto *condition_value = impl.value(condition);
        auto *then_bb = impl.block(then_block);
        auto *else_bb = impl.block(else_block);
        auto *merge_bb = impl.block(merge_block);
        if (condition_value == nullptr || !condition_value->getType()->isIntegerTy(1u)) {
            impl.error("Builder::If: the condition must be an i1 value");
            _ended = true;
            return;
        }
        if (then_bb == nullptr || else_bb == nullptr || merge_bb == nullptr) {
            impl.error("Builder::If: invalid block handle");
            _ended = true;
            return;
        }
        if (!impl.require_open_block("Builder::If")) {
            _ended = true;
            return;
        }
        _condition_block = impl.current_block_id;
        _then_block = then_block;
        _else_block = else_block;
        _merge_block = merge_block;
        impl.ir->CreateCondBr(condition_value, then_bb, else_bb);
        impl.set_build_point(then_bb, then_block);
    });
}

Builder::If::~If() noexcept {
    if (!_ended) { make_end_if(); }
}

void Builder::If::make_begin_else() noexcept {
    if (_builder == nullptr || _ended || _in_else) { return; }
    guarded_call(_builder->_impl->diagnostics, "Builder::If::make_begin_else", [this] {
        auto &impl = *_builder->_impl;
        auto *else_bb = impl.block(_else_block);
        auto *merge_bb = impl.block(_merge_block);
        if (else_bb == nullptr || merge_bb == nullptr) {
            impl.error("Builder::If::make_begin_else: invalid block handle");
            return;
        }
        // Close the current arm (even if nested If/Loop blocks moved current_block
        // away from the original then_bb).
        if (impl.current_block != nullptr && impl.current_block != merge_bb &&
            !impl.is_current_block_terminated()) {
            impl.ir->CreateBr(merge_bb);
        }
        impl.set_build_point(else_bb, _else_block);
        _in_else = true;
    });
}

void Builder::If::make_end_if() noexcept {
    if (_builder == nullptr || _ended) { return; }
    guarded_call(_builder->_impl->diagnostics, "Builder::If::make_end_if", [this] {
        auto &impl = *_builder->_impl;
        auto *else_bb = impl.block(_else_block);
        auto *merge_bb = impl.block(_merge_block);
        if (merge_bb == nullptr) {
            impl.error("Builder::If::make_end_if: invalid merge block");
            _ended = true;
            return;
        }
        if (impl.current_block != nullptr && impl.current_block != merge_bb &&
            !impl.is_current_block_terminated()) {
            impl.ir->CreateBr(merge_bb);
        }
        // If no else arm was opened, terminate the synthesized else block so
        // the CFG stays well-formed for LLVM/DXIL verification.
        if (!_in_else && else_bb != nullptr && else_bb->getTerminator() == nullptr) {
            impl.ir->SetInsertPoint(else_bb);
            impl.ir->CreateBr(merge_bb);
        }
        impl.set_build_point(merge_bb, _merge_block);
        _ended = true;
    });
}

Builder::Loop::Loop(Builder &builder, luisa::string_view name) noexcept : _builder{&builder} {
    _ended = false;
    if (builder._impl == nullptr) {
        _ended = true;
        return;
    }
    guarded_call(builder._impl->diagnostics, "Builder::Loop::Loop", [this, &builder, name] {
        auto &impl = *builder._impl;
        if (!impl.require_open_block("Builder::Loop")) {
            _ended = true;
            return;
        }
        auto *function = impl.current_block->getParent();
        auto prefix = terminated(name);
        auto make_name = [&prefix](const char *suffix) noexcept -> std::string {
            if (prefix.empty()) { return std::string{suffix}; }
            std::string out{prefix.data(), prefix.size()};
            out.append(".");
            out.append(suffix);
            return out;
        };
        auto *header = llvm::BasicBlock::Create(*impl.context, make_name("header"), function);
        auto *body = llvm::BasicBlock::Create(*impl.context, make_name("body"), function);
        auto *latch = llvm::BasicBlock::Create(*impl.context, make_name("latch"), function);
        auto *merge = llvm::BasicBlock::Create(*impl.context, make_name("end"), function);
        _header_block = BlockId{impl.blocks.push(header)};
        _body_block = BlockId{impl.blocks.push(body)};
        _latch_block = BlockId{impl.blocks.push(latch)};
        _merge_block = BlockId{impl.blocks.push(merge)};
        impl.ir->CreateBr(header);
        impl.set_build_point(header, _header_block);
    });
}

Builder::Loop::~Loop() noexcept {
    if (!_ended) { make_end_loop(); }
}

void Builder::Loop::make_begin_body(ValueId condition) noexcept {
    if (_builder == nullptr || _ended) { return; }
    guarded_call(_builder->_impl->diagnostics, "Builder::Loop::make_begin_body", [this, condition] {
        auto &impl = *_builder->_impl;
        if (_body_started) {
            impl.error("Builder::Loop::make_begin_body: the body has already been started");
            return;
        }
        auto *condition_value = impl.value(condition);
        auto *header = impl.block(_header_block);
        auto *body = impl.block(_body_block);
        auto *merge = impl.block(_merge_block);
        if (condition_value == nullptr || !condition_value->getType()->isIntegerTy(1u)) {
            impl.error("Builder::Loop::make_begin_body: the condition must be an i1 value");
            return;
        }
        if (header == nullptr || body == nullptr || merge == nullptr) {
            impl.error("Builder::Loop::make_begin_body: invalid block handle");
            return;
        }
        if (impl.current_block == header && !impl.is_current_block_terminated()) {
            impl.ir->CreateCondBr(condition_value, body, merge);
        }
        impl.set_build_point(body, _body_block);
        _body_started = true;
    });
}

void Builder::Loop::make_continue() noexcept {
    if (_builder == nullptr || _ended) { return; }
    guarded_call(_builder->_impl->diagnostics, "Builder::Loop::make_continue", [this] {
        auto &impl = *_builder->_impl;
        auto *latch = impl.block(_latch_block);
        if (latch == nullptr) {
            impl.error("Builder::Loop::make_continue: invalid block handle");
            return;
        }
        if (impl.current_block != nullptr && impl.current_block != latch &&
            !impl.is_current_block_terminated()) {
            impl.ir->CreateBr(latch);
        }
        impl.set_build_point(latch, _latch_block);
    });
}

void Builder::Loop::make_break() noexcept {
    if (_builder == nullptr || _ended) { return; }
    guarded_call(_builder->_impl->diagnostics, "Builder::Loop::make_break", [this] {
        auto &impl = *_builder->_impl;
        auto *merge = impl.block(_merge_block);
        if (merge == nullptr) {
            impl.error("Builder::Loop::make_break: invalid merge block");
            return;
        }
        if (impl.current_block != nullptr && impl.current_block != merge &&
            !impl.is_current_block_terminated()) {
            impl.ir->CreateBr(merge);
        }
    });
}

void Builder::Loop::make_back_edge(LoopUnrollHint hint, uint32_t count) noexcept {
    if (_builder == nullptr || _ended) { return; }
    guarded_call(_builder->_impl->diagnostics, "Builder::Loop::make_back_edge", [this, hint, count] {
        auto &impl = *_builder->_impl;
        auto *header = impl.block(_header_block);
        auto *latch = impl.block(_latch_block);
        auto *merge = impl.block(_merge_block);
        if (header == nullptr || latch == nullptr || merge == nullptr) {
            impl.error("Builder::Loop::make_back_edge: invalid block handle");
            _ended = true;
            return;
        }
        if (impl.current_block != nullptr && impl.current_block != merge &&
            !impl.is_current_block_terminated()) {
            impl.ir->CreateBr(header);
            _builder->attach_loop_unroll_metadata(impl.current_block_id, hint, count);
        }
        impl.set_build_point(merge, _merge_block);
        _ended = true;
    });
}

void Builder::Loop::make_end_loop() noexcept {
    if (_builder == nullptr || _ended) { return; }
    guarded_call(_builder->_impl->diagnostics, "Builder::Loop::make_end_loop", [this] {
        auto &impl = *_builder->_impl;
        auto *header = impl.block(_header_block);
        auto *latch = impl.block(_latch_block);
        auto *merge = impl.block(_merge_block);
        if (merge == nullptr) {
            impl.error("Builder::Loop::make_end_loop: invalid merge block");
            _ended = true;
            return;
        }
        if (!_body_started) {
            // Nothing was emitted into the body: close the header directly.
            if (header != nullptr && impl.current_block == header &&
                !impl.is_current_block_terminated()) {
                impl.ir->CreateBr(merge);
            }
        } else {
            if (impl.current_block != nullptr && impl.current_block != latch &&
                impl.current_block != merge && !impl.is_current_block_terminated()) {
                if (latch != nullptr) { impl.ir->CreateBr(latch); }
            }
            if (latch != nullptr && latch->getTerminator() == nullptr && header != nullptr) {
                impl.ir->SetInsertPoint(latch);
                impl.ir->CreateBr(header);
            }
        }
        impl.set_build_point(merge, _merge_block);
        _ended = true;
    });
}

}// namespace luisa::dxil