// dxil_container_bridge.cpp - DXIL container assembly, validation and
// container-header (retail) hashing for luisa::dxil.
//
// Adapted from tools/clang/tools/dxcvalidator/dxcvalidator.cpp plus
// lib/DxilContainer/DxilContainerAssembler.cpp and lib/DxilHash/DxilHash.cpp,
// with the COM/ETW/DxcResult boilerplate removed:
//   * bitcode is serialized with llvm::WriteBitcodeToFile into an
//     AbstractMemoryStream owned by the DXC thread allocator,
//   * hlsl::SerializeDxilContainerForModule assembles SFI0/ISG1/OSG1/PSG1/RDAT/
//     PSV0/RTS0/ILDB/STAT/HASH/DXIL/PRIV into one DXBC container,
//   * hlsl::ValidateDxilContainer performs full validation,
//   * ComputeHashRetail / PreviewByPassHash fill DxilContainerHeader::Hash.
//
// Hard-failure contract: every entry point is noexcept; hlsl::Exception and
// std::exception are reported into Diagnostics/return values and never escape.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

#include <luisa/core/logging.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>

#include "dxil_internal.h"

#include "dxc/Support/FileIOHelper.h"
#include "dxc/Support/Global.h"
#include "dxc/Support/WinIncludes.h"

#include "dxc/DXIL/DxilModule.h"
#include "dxc/DXIL/DxilShaderModel.h"
#include "dxc/DxilContainer/DxilContainer.h"
#include "dxc/DxilContainer/DxilContainerAssembler.h"
#include "dxc/DxilHash/DxilHash.h"
#include "dxc/DxilValidation/DxilValidation.h"

#include "llvm/Bitcode/ReaderWriter.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/raw_ostream.h"

namespace luisa::dxil {

namespace {

[[nodiscard]] luisa::string_view view_of(const char *text) noexcept {
    return text == nullptr ? luisa::string_view{} : luisa::string_view{text};
}

// Allocation-free HRESULT formatting for error reporting paths.
void append_hr_error(Diagnostics &diags, const char *prefix, long hr) noexcept {
    char buffer[256];
    auto value = static_cast<unsigned long>(static_cast<uint32_t>(hr));
    auto written = std::snprintf(buffer, sizeof(buffer), "%s (HRESULT=0x%08lX)",
                                prefix == nullptr ? "DXIL container failure" : prefix,
                                value);
    if (written < 0) {
        detail::append_diag(diags, DiagnosticSeverity::Error, view_of(prefix));
        return;
    }
    auto length = static_cast<size_t>(written) < sizeof(buffer)
                      ? static_cast<size_t>(written)
                      : sizeof(buffer) - 1u;
    detail::append_diag(diags, DiagnosticSeverity::Error,
                        luisa::string_view{buffer, length});
}

// Splits the validator output stream into individual diagnostics. DXC prefixes
// each line with "error: ", "warning: " or "note: "; anything else is treated as
// an error because validation only prints text when it rejects the container.
void append_diag_text(Diagnostics &diags, const std::string &text) noexcept {
    size_t pos = 0;
    while (pos < text.size()) {
        auto end = text.find('\n', pos);
        if (end == std::string::npos) { end = text.size(); }
        auto begin = pos;
        pos = end + 1u;
        // Trim CR and surrounding blanks.
        while (begin < end && (text[begin] == ' ' || text[begin] == '\t' ||
                               text[begin] == '\r')) {
            ++begin;
        }
        while (end > begin && (text[end - 1u] == ' ' || text[end - 1u] == '\t' ||
                               text[end - 1u] == '\r')) {
            --end;
        }
        if (begin == end) { continue; }
        luisa::string_view line{text.data() + begin, end - begin};
        auto severity = DiagnosticSeverity::Error;
        if (line.starts_with("warning:")) {
            severity = DiagnosticSeverity::Warning;
        } else if (line.starts_with("note:") || line.starts_with("remark:")) {
            severity = DiagnosticSeverity::Info;
        }
        detail::append_diag(diags, severity, line);
    }
}

// Minimal raw_ostream adaptor over an AbstractMemoryStream. Unlike
// dxcapi.impl.h's raw_stream_ostream this variant never uses IFT-style macros;
// write failures are latched and surfaced through has_error()/failed().
class MemoryStreamOStream final : public llvm::raw_ostream {

private:
    hlsl::AbstractMemoryStream *_stream{nullptr};
    bool _failed{false};

    void write_impl(const char *ptr, size_t size) override {
        if (_stream == nullptr || _failed) { return; }
        if (size == 0u) { return; }
        ULONG written = 0u;
        if (FAILED(_stream->Write(ptr, static_cast<ULONG>(size), &written)) ||
            written != static_cast<ULONG>(size)) {
            _failed = true;
        }
    }

    [[nodiscard]] uint64_t current_pos() const override {
        return _stream == nullptr ? 0u : static_cast<uint64_t>(_stream->GetPosition());
    }

public:
    explicit MemoryStreamOStream(hlsl::AbstractMemoryStream *stream) noexcept
        : llvm::raw_ostream{/*Unbuffered=*/true}, _stream{stream} {}

    ~MemoryStreamOStream() noexcept override {
        this->flush();
    }

    [[nodiscard]] bool has_error() const override { return _failed; }

    [[nodiscard]] bool failed() const noexcept { return _failed; }
};

// Copies the logical content of a memory stream into a luisa::vector<std::byte>.
[[nodiscard]] bool copy_stream_bytes(hlsl::AbstractMemoryStream *stream,
                                    luisa::vector<std::byte> &out) noexcept {
    out.clear();
    if (stream == nullptr) { return false; }
    auto *ptr = stream->GetPtr();
    auto size = static_cast<size_t>(stream->GetPtrSize());
    if (ptr == nullptr || size == 0u) { return false; }
    auto *first = reinterpret_cast<const std::byte *>(ptr);
    out.assign(first, first + size);
    return true;
}

// Makes room for the container-header hash exactly like
// dxcvalidator.cpp:HashAndUpdate(): pre-release shader models get the fixed
// "preview bypass" digest, everything else is hashed from
// offsetof(DxilContainerHeader, Version) up to ContainerSizeInBytes.
[[nodiscard]] bool update_container_header_hash(std::byte *bytes, size_t size) noexcept {
    if (bytes == nullptr || size < sizeof(hlsl::DxilContainerHeader)) { return false; }
    auto *header = reinterpret_cast<hlsl::DxilContainerHeader *>(bytes);
    if (hlsl::IsDxilContainerLike(bytes, size) == nullptr) { return false; }
    bool is_pre_release = false;
    if (auto *program_header = hlsl::GetDxilProgramHeader(header, hlsl::DFCC_DXIL)) {
        auto program_version = static_cast<int>(program_header->ProgramVersion);
        auto major = (program_version >> 4) & 0xF;
        auto minor = program_version & 0xF;
        is_pre_release = hlsl::ShaderModel::IsPreReleaseShaderModel(major, minor);
    }
    if (is_pre_release) {
        // Preview shaders bypass validation on preview runtimes.
        std::memcpy(header->Hash.Digest, hlsl::PreviewByPassHash.Digest,
                    sizeof(header->Hash.Digest));
        return true;
    }
    constexpr auto hash_start_offset =
        static_cast<uint32_t>(offsetof(hlsl::DxilContainerHeader, Version));
    if (header->ContainerSizeInBytes < hash_start_offset ||
        static_cast<size_t>(header->ContainerSizeInBytes) > size) {
        return false;
    }
    auto *data_to_hash = reinterpret_cast<const BYTE *>(header) + hash_start_offset;
    auto amount_to_hash = header->ContainerSizeInBytes - hash_start_offset;
    // ComputeHashRetail lives at global scope in dxc/DxilHash/DxilHash.h.
    ::ComputeHashRetail(data_to_hash, static_cast<UINT32>(amount_to_hash),
                        header->Hash.Digest);
    return true;
}

}// namespace

namespace detail {

bool serialize_and_validate_container(llvm::Module &module,
                                     hlsl::DxilModule &dxil_module,
                                     const BuildOptions &options,
                                     BuildResult &out_result) noexcept {
    // Provides the default IMalloc required by hlsl::CreateMemoryStream.
    ScopedThreadMalloc thread_malloc;
    try {
        auto *imalloc = ::DxcGetThreadMallocNoRef();
        if (imalloc == nullptr) {
            detail::append_diag(out_result.diagnostics, DiagnosticSeverity::Error,
                                "DXIL container assembly requires the DXC thread allocator, "
                                "but none is installed on this thread.");
            return false;
        }

        // ------------------------------------------------------------------
        // 1. Canonical LLVM 3.7 bitcode (preserving use-list order, as DXC does).
        // ------------------------------------------------------------------
        // Ensure `!llvm.ident` is always present in serialized DXIL modules.
        // AMD's D3D12 shader compiler (`amdxc64.dll`) crashes with an access
        // violation (0xC0000005) during `CreateComputePipelineState` when
        // `!llvm.ident` is absent, even though DXIL validation accepts it.
        // DXC always emits `!llvm.ident`, and DxilValidation allowlists it.
        if (module.getNamedMetadata("llvm.ident") == nullptr) {
            auto &ctx = module.getContext();
            auto *ident = module.getOrInsertNamedMetadata("llvm.ident");
            llvm::Metadata *operands[1] = {
                llvm::MDString::get(ctx, "luisa-dxil 1.0")};
            ident->addOperand(llvm::MDNode::get(ctx, operands));
        }

        CComPtr<hlsl::AbstractMemoryStream> bitcode_stream;
        HRESULT hr = hlsl::CreateMemoryStream(imalloc, &bitcode_stream);
        if (FAILED(hr) || bitcode_stream.p == nullptr) {
            append_hr_error(out_result.diagnostics,
                            "Failed to allocate the DXIL bitcode stream", hr);
            return false;
        }
        {
            MemoryStreamOStream bitcode_ostream{bitcode_stream.p};
            llvm::WriteBitcodeToFile(&module, bitcode_ostream,
                                     /*ShouldPreserveUseListOrder=*/true);
            bitcode_ostream.flush();
            if (bitcode_ostream.failed()) {
                detail::append_diag(out_result.diagnostics, DiagnosticSeverity::Error,
                                    "Failed to serialize the LLVM 3.7 DXIL bitcode.");
                return false;
            }
        }
        // The bitcode is captured before container assembly because
        // SerializeDxilContainerForModule strips reflection/root-signature/
        // subobject/debug metadata from the in-memory module.
        if (options.emit_bitcode) {
            if (!copy_stream_bytes(bitcode_stream.p, out_result.bitcode_bytes)) {
                detail::append_diag(out_result.diagnostics, DiagnosticSeverity::Error,
                                    "Failed to copy the serialized DXIL bitcode.");
                return false;
            }
        }

        // ------------------------------------------------------------------
        // 2. Container part selection flags.
        // ------------------------------------------------------------------
        auto flags = hlsl::SerializeDxilFlags::None;
        if (options.emit_reflection) {
            flags |= hlsl::SerializeDxilFlags::IncludeReflectionPart;
        }
        if (options.strip_reflection) {
            flags |= hlsl::SerializeDxilFlags::StripReflectionFromDxilPart;
        }
        if (options.strip_root_signature) {
            flags |= hlsl::SerializeDxilFlags::StripRootSignature;
        }
        if (!options.debug_name.empty()) {
            flags |= hlsl::SerializeDxilFlags::IncludeDebugNamePart;
        }

        // ------------------------------------------------------------------
        // 3. Output streams (final container + optional STAT reflection blob).
        // ------------------------------------------------------------------
        CComPtr<hlsl::AbstractMemoryStream> final_stream;
        hr = hlsl::CreateMemoryStream(imalloc, &final_stream);
        if (FAILED(hr) || final_stream.p == nullptr) {
            append_hr_error(out_result.diagnostics,
                            "Failed to allocate the DXIL container stream", hr);
            return false;
        }
        CComPtr<hlsl::AbstractMemoryStream> reflection_stream;
        if (options.emit_reflection) {
            hr = hlsl::CreateMemoryStream(imalloc, &reflection_stream);
            if (FAILED(hr) || reflection_stream.p == nullptr) {
                append_hr_error(out_result.diagnostics,
                                "Failed to allocate the DXIL reflection stream", hr);
                return false;
            }
        }

        // ------------------------------------------------------------------
        // 4. Container assembly: SFI0, ISG1/OSG1/PSG1, RDAT(+VERS), PSV0, RTS0,
        //    ILDB, STAT, HASH, DXIL and PRIV parts (in this exact order).
        // ------------------------------------------------------------------
        hlsl::DxilShaderHash shader_hash{};
        hlsl::SerializeDxilContainerForModule(
            &dxil_module, bitcode_stream.p,
            /*DXCVersionInfo=*/nullptr, final_stream.p,
            llvm::StringRef{options.debug_name.data(), options.debug_name.size()},
            flags, &shader_hash, reflection_stream.p,
            /*pRootSigStreamOut=*/nullptr,
            options.private_data.empty()
                ? nullptr
                : const_cast<std::byte *>(options.private_data.data()),
            options.private_data.size());

        // ------------------------------------------------------------------
        // 5. HASH part digest -> luisa::Hash128.
        // ------------------------------------------------------------------
        luisa::span<std::uint8_t> digest{shader_hash.Digest,
                                        hlsl::DxilContainerHashSize};
        out_result.shader_hash = luisa::Hash128{digest};

        // ------------------------------------------------------------------
        // 6. Copy the assembled container (and STAT reflection part) out.
        // ------------------------------------------------------------------
        if (!copy_stream_bytes(final_stream.p, out_result.container_bytes)) {
            detail::append_diag(out_result.diagnostics, DiagnosticSeverity::Error,
                                "DXIL container assembly produced no container bytes.");
            return false;
        }
        if (reflection_stream.p != nullptr) {
            // A STAT part is optional; an empty reflection stream is not fatal.
            (void)copy_stream_bytes(reflection_stream.p, out_result.reflection_bytes);
        }

        // ------------------------------------------------------------------
        // 7. Validation, then container-header (retail) hashing.
        // ------------------------------------------------------------------
        if (!options.skip_validation) {
            std::string diag_text;
            HRESULT validation_status = E_FAIL;
            {
                llvm::raw_string_ostream diag_stream{diag_text};
                validation_status = hlsl::ValidateDxilContainer(
                    out_result.container_bytes.data(),
                    static_cast<uint32_t>(out_result.container_bytes.size()),
                    diag_stream);
                diag_stream.flush();
            }
            if (!diag_text.empty()) { append_diag_text(out_result.diagnostics, diag_text); }
            if (FAILED(validation_status)) {
                detail::append_diag(out_result.diagnostics, DiagnosticSeverity::Error,
                                    "DXIL container validation failed.");
                return false;
            }
            if (!update_container_header_hash(out_result.container_bytes.data(),
                                             out_result.container_bytes.size())) {
                detail::append_diag(out_result.diagnostics, DiagnosticSeverity::Error,
                                    "Failed to compute the DXIL container-header hash.");
                return false;
            }
        }
        return true;
    } catch (const hlsl::Exception &e) {
        append_hr_error(out_result.diagnostics,
                        "DXIL container assembly failed", e.hr);
        if (!e.msg.empty()) {
            detail::append_diag(out_result.diagnostics, DiagnosticSeverity::Error,
                                view_of(e.msg.c_str()));
        }
        return false;
    } catch (const std::exception &e) {
        detail::append_diag(out_result.diagnostics, DiagnosticSeverity::Error,
                            "DXIL container assembly failed: ");
        detail::append_diag(out_result.diagnostics, DiagnosticSeverity::Error,
                            view_of(e.what()));
        return false;
    } catch (...) {
        detail::append_diag(out_result.diagnostics, DiagnosticSeverity::Error,
                            "DXIL container assembly failed with an unknown native exception.");
        return false;
    }
}

ValidationResult validate_dxil_container_bytes(luisa::span<const std::byte> container_bytes,
                                              bool update_hash_in_place) noexcept {
    ValidationResult result;
    ScopedThreadMalloc thread_malloc;
    try {
        if (container_bytes.empty()) {
            detail::append_diag(result.diagnostics, DiagnosticSeverity::Error,
                                "Cannot validate an empty DXIL container.");
            return result;
        }
        std::string diag_text;
        HRESULT validation_status = E_FAIL;
        {
            llvm::raw_string_ostream diag_stream{diag_text};
            validation_status = hlsl::ValidateDxilContainer(
                container_bytes.data(),
                static_cast<uint32_t>(container_bytes.size()),
                diag_stream);
            diag_stream.flush();
        }
        if (!diag_text.empty()) { append_diag_text(result.diagnostics, diag_text); }
        result.valid = SUCCEEDED(validation_status);
        if (!result.valid) {
            detail::append_diag(result.diagnostics, DiagnosticSeverity::Error,
                                "DXIL container validation failed.");
            return result;
        }
        if (update_hash_in_place) {
            auto *first = container_bytes.data();
            result.updated_container_bytes.assign(first, first + container_bytes.size());
            if (!update_container_header_hash(result.updated_container_bytes.data(),
                                             result.updated_container_bytes.size())) {
                detail::append_diag(result.diagnostics, DiagnosticSeverity::Error,
                                    "Failed to compute the DXIL container-header hash.");
                result.valid = false;
            }
        }
        return result;
    } catch (const hlsl::Exception &e) {
        append_hr_error(result.diagnostics, "DXIL container validation failed", e.hr);
        if (!e.msg.empty()) {
            detail::append_diag(result.diagnostics, DiagnosticSeverity::Error,
                                view_of(e.msg.c_str()));
        }
        result.valid = false;
        return result;
    } catch (const std::exception &e) {
        detail::append_diag(result.diagnostics, DiagnosticSeverity::Error,
                            "DXIL container validation failed: ");
        detail::append_diag(result.diagnostics, DiagnosticSeverity::Error,
                            view_of(e.what()));
        result.valid = false;
        return result;
    } catch (...) {
        detail::append_diag(result.diagnostics, DiagnosticSeverity::Error,
                            "DXIL container validation failed with an unknown native exception.");
        result.valid = false;
        return result;
    }
}

luisa::vector<std::byte> sign_dxil_container_retail_hash(
    luisa::span<const std::byte> container_bytes) noexcept {
    luisa::vector<std::byte> signed_bytes;
    ScopedThreadMalloc thread_malloc;
    try {
        if (container_bytes.size() < sizeof(hlsl::DxilContainerHeader)) {
            LUISA_WARNING("dxil: cannot sign a {} byte container; a DXBC header needs {} bytes.",
                          container_bytes.size(), sizeof(hlsl::DxilContainerHeader));
            return signed_bytes;
        }
        auto *first = container_bytes.data();
        signed_bytes.assign(first, first + container_bytes.size());
        if (!update_container_header_hash(signed_bytes.data(), signed_bytes.size())) {
            LUISA_WARNING("dxil: container is not a valid DXBC container; hashing skipped.");
            signed_bytes.clear();
        }
    } catch (const hlsl::Exception &e) {
        LUISA_WARNING("dxil: container-header hashing failed (HRESULT 0x{:08X}).",
                      static_cast<unsigned>(static_cast<uint32_t>(e.hr)));
        signed_bytes.clear();
    } catch (const std::exception &e) {
        LUISA_WARNING("dxil: container-header hashing failed: {}", view_of(e.what()));
        signed_bytes.clear();
    } catch (...) {
        LUISA_WARNING("dxil: container-header hashing failed with an unknown native exception.");
        signed_bytes.clear();
    }
    return signed_bytes;
}

}// namespace detail

}// namespace luisa::dxil