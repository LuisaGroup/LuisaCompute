#!/usr/bin/env python3
"""Generates src/ext/dxil_builder/src/dxil_disassembler_bridge.cpp from the
upstream DXC disassembler helper block, applying the documented portability and
error-handling adaptations."""

from pathlib import Path
import re

UPSTREAM = Path("D:/DirectXShaderCompiler/tools/clang/tools/dxcompiler/dxcdisassembler.cpp")
OUT = Path("D:/semevia/thirdparty/LuisaCompute/src/ext/dxil_builder/src/dxil_disassembler_bridge.cpp")

lines = UPSTREAM.read_text(encoding="utf-8").splitlines(keepends=True)
# Verbatim helper block: everything inside the upstream anonymous namespace,
# i.e. from the line after "namespace {" up to the line before "} // namespace".
assert lines[45].strip() == "namespace {", lines[45]
helpers = "".join(lines[46:1377])
assert lines[1377].strip() == "} // namespace", lines[1377]

# 1. Replace MSVC-only _stricmp with a portable ASCII comparison helper.
helpers = helpers.replace("!_stricmp(", "!ascii_case_equals(")
helpers = helpers.replace("0 == _stricmp(", "ascii_case_equals(")
assert "_stricmp" not in helpers

HEADER = r'''// dxil_disassembler_bridge.cpp - annotated textual DXIL disassembly for luisa::dxil.
//
// Adapted from tools/clang/tools/dxcompiler/dxcdisassembler.cpp (printing helpers
// L46-L1378 plus dxcutil::Disassemble L1382-L1589), with three deliberate
// differences:
//   * the upstream debug-container unwrapping step is dropped completely: this
//     bridge never unwraps PDB containers (no DXIL PDB helpers are referenced),
//   * IDxcBlob plumbing is replaced by a luisa::span<std::byte> entry point, and
//     every IFT/IFR macro (which report failures by raising hlsl::Exception) is
//     replaced by explicit diagnostics + early returns,
//   * generated/DxcDisassembler.inc provides the opcode-signature table used by
//     the DxcAssemblyAnnotationWriter to annotate dx.op.* calls.
//
// Accepted inputs, in the same order the upstream disassembler probes them:
//   1. a full DXIL container (fourCC "DXBC") with SFI0/ISG1/OSG1/PSG1/ILDN/HASH/
//      PSV0/RDAT/STAT/DXIL parts,
//   2. a standalone DxilProgramHeader blob,
//   3. raw LLVM 3.7 bitcode.
//
// Hard-failure contract: noexcept; hlsl::Exception and std::exception are
// translated into DisassembleResult::diagnostics and never escape.

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>

#include <luisa/core/logging.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>

#include "dxil_internal.h"

#include "dxc/Support/FileIOHelper.h"
#include "dxc/Support/Global.h"
#include "dxc/Support/WinIncludes.h"

#include "dxc/DXIL/DxilConstants.h"
#include "dxc/DXIL/DxilInstructions.h"
#include "dxc/DXIL/DxilModule.h"
#include "dxc/DXIL/DxilOperations.h"
#include "dxc/DXIL/DxilResource.h"
#include "dxc/DXIL/DxilResourceProperties.h"
#include "dxc/DXIL/DxilShaderModel.h"
#include "dxc/DXIL/DxilUtil.h"
#include "dxc/DxilContainer/DxilContainer.h"
#include "dxc/DxilContainer/DxilPipelineStateValidation.h"
#include "dxc/DxilContainer/DxilRuntimeReflection.h"
#include "dxc/HLSL/ComputeViewIdState.h"
#include "dxc/HLSL/HLMatrixType.h"

#include "llvm/IR/AssemblyAnnotationWriter.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/DiagnosticPrinter.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/FormattedStream.h"
#include "llvm/Support/raw_ostream.h"

#include <assert.h>// required by DxilPipelineStateValidation.h

using namespace llvm;
using namespace hlsl;
using namespace hlsl::DXIL;

namespace {

// Case-insensitive ASCII comparison standing in for MSVC's _stricmp, used to
// decode the SV_Depth*/SV_Coverage/SV_StencilRef special registers.
bool ascii_case_equals(const char *lhs, const char *rhs) {
  if (lhs == nullptr || rhs == nullptr)
    return lhs == rhs;
  while (*lhs != '\0' && *rhs != '\0') {
    char a = *lhs++;
    char b = *rhs++;
    if (a >= 'A' && a <= 'Z')
      a = static_cast<char>(a - 'A' + 'a');
    if (b >= 'A' && b <= 'Z')
      b = static_cast<char>(b - 'A' + 'a');
    if (a != b)
      return false;
  }
  return *lhs == '\0' && *rhs == '\0';
}

'''

PRAGMA_PUSH = r'''// Verbatim DXC printing helpers (vendor-style code kept close to upstream).
// Their exhaustive-enumerator switches predate newer DXIL enums, so silence
// -Wswitch for this block only; the facade below keeps full warning coverage.
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wswitch"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wswitch"
#elif defined(_MSC_VER)
#pragma warning(push)
#endif

'''

PRAGMA_POP = r'''#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#elif defined(_MSC_VER)
#pragma warning(pop)
#endif

'''

FOOTER = r'''}// namespace

namespace luisa::dxil::detail {

namespace {

[[nodiscard]] luisa::string_view view_of(const char *text) noexcept {
    return text == nullptr ? luisa::string_view{} : luisa::string_view{text};
}

// Allocation-free HRESULT formatting for error reporting paths.
void append_hr_error(Diagnostics &diags, const char *prefix, long hr) noexcept {
    char buffer[256];
    auto value = static_cast<unsigned long>(static_cast<uint32_t>(hr));
    auto written = std::snprintf(buffer, sizeof(buffer), "%s (HRESULT=0x%08lX)",
                                 prefix == nullptr ? "DXIL disassembly failure" : prefix,
                                 value);
    if (written < 0) {
        append_diag(diags, DiagnosticSeverity::Error, view_of(prefix));
        return;
    }
    auto length = static_cast<size_t>(written) < sizeof(buffer)
                      ? static_cast<size_t>(written)
                      : sizeof(buffer) - 1u;
    append_diag(diags, DiagnosticSeverity::Error,
                luisa::string_view{buffer, length});
}

// Appends a trimmed, possibly multi-line, text blob as a single diagnostic.
void append_text_diag(Diagnostics &diags, DiagnosticSeverity severity,
                      const std::string &text) noexcept {
    auto begin = text.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) { return; }
    auto end = text.find_last_not_of(" \t\r\n");
    append_diag(diags, severity,
                luisa::string_view{text.data() + begin, end - begin + 1u});
}

}// namespace

// Standalone annotated textual disassembly: DXBC container, DxilProgramHeader
// blob or raw LLVM 3.7 bitcode. Never raises.
DisassembleResult
disassemble_dxil_bytes(luisa::span<const std::byte> container_or_bitcode_bytes) noexcept {
    DisassembleResult result;
    try {
        if (container_or_bitcode_bytes.empty()) {
            append_diag(result.diagnostics, DiagnosticSeverity::Error,
                        "Cannot disassemble an empty DXIL buffer.");
            return result;
        }
        const char *pIL =
            reinterpret_cast<const char *>(container_or_bitcode_bytes.data());
        uint32_t pILLength =
            static_cast<uint32_t>(container_or_bitcode_bytes.size());
        const char *pReflectionIL = nullptr;
        uint32_t pReflectionILLength = 0;
        const DxilPartHeader *pRDATPart = nullptr;

        std::string annotated;
        llvm::raw_string_ostream stream{annotated};

        if (const DxilContainerHeader *pContainer =
                IsDxilContainerLike(pIL, pILLength)) {
            // ---- DXIL container -------------------------------------------
            if (!IsValidDxilContainer(pContainer, pILLength)) {
                append_diag(result.diagnostics, DiagnosticSeverity::Error,
                            "Invalid DXIL container: structural framing check failed.");
                return result;
            }
            // SFI0: required feature flags.
            DxilPartIterator it =
                std::find_if(begin(pContainer), end(pContainer),
                             DxilPartIsType(DFCC_FeatureInfo));
            if (it != end(pContainer)) {
                PrintFeatureInfo(
                    reinterpret_cast<const DxilShaderFeatureInfo *>(
                        GetDxilPartData(*it)),
                    stream, /*comment*/ ";");
            }
            // ISG1 / OSG1 / PSG1: program signatures.
            it = std::find_if(begin(pContainer), end(pContainer),
                              DxilPartIsType(DFCC_InputSignature));
            if (it != end(pContainer)) {
                PrintSignature(
                    "Input",
                    reinterpret_cast<const DxilProgramSignature *>(
                        GetDxilPartData(*it)),
                    true, stream, /*comment*/ ";");
            }
            it = std::find_if(begin(pContainer), end(pContainer),
                              DxilPartIsType(DFCC_OutputSignature));
            if (it != end(pContainer)) {
                PrintSignature(
                    "Output",
                    reinterpret_cast<const DxilProgramSignature *>(
                        GetDxilPartData(*it)),
                    false, stream, /*comment*/ ";");
            }
            it = std::find_if(begin(pContainer), end(pContainer),
                              DxilPartIsType(DFCC_PatchConstantSignature));
            if (it != end(pContainer)) {
                PrintSignature(
                    "Patch Constant",
                    reinterpret_cast<const DxilProgramSignature *>(
                        GetDxilPartData(*it)),
                    false, stream, /*comment*/ ";");
            }
            // ILDN: debug name.
            it = std::find_if(begin(pContainer), end(pContainer),
                              DxilPartIsType(DFCC_ShaderDebugName));
            if (it != end(pContainer)) {
                const char *pDebugName = nullptr;
                if (!GetDxilShaderDebugName(*it, &pDebugName, nullptr)) {
                    stream << "; shader debug name present; corruption detected\n";
                } else if (pDebugName && *pDebugName) {
                    stream << "; shader debug name: " << pDebugName << "\n";
                }
            }
            // HASH: program digest computed by the container assembler.
            it = std::find_if(begin(pContainer), end(pContainer),
                              DxilPartIsType(DFCC_ShaderHash));
            if (it != end(pContainer)) {
                const DxilShaderHash *pHashContent =
                    reinterpret_cast<const DxilShaderHash *>(GetDxilPartData(*it));
                stream << "; shader hash: ";
                for (int i = 0; i < 16; ++i) {
                    stream << llvm::format("%.2x", pHashContent->Digest[i]);
                }
                if (pHashContent->Flags &
                    (uint32_t)DxilShaderHashFlags::IncludesSource) {
                    stream << " (includes source)";
                }
                stream << "\n";
            }
            // DXIL program part, preferring ILDB (debug-bearing bitcode).
            DxilPartIterator program_it =
                std::find_if(begin(pContainer), end(pContainer),
                             DxilPartIsType(DFCC_DXIL));
            DxilPartIterator debug_it =
                std::find_if(begin(pContainer), end(pContainer),
                             DxilPartIsType(DFCC_ShaderDebugInfoDXIL));
            if (debug_it != end(pContainer)) { program_it = debug_it; }
            if (program_it == end(pContainer)) {
                append_diag(result.diagnostics, DiagnosticSeverity::Error,
                            "DXIL container holds neither a DXIL nor an ILDB program part.");
                return result;
            }
            const DxilProgramHeader *pProgramHeader =
                reinterpret_cast<const DxilProgramHeader *>(
                    GetDxilPartData(*program_it));
            if (!IsValidDxilProgramHeader(pProgramHeader, (*program_it)->PartSize)) {
                append_diag(result.diagnostics, DiagnosticSeverity::Error,
                            "Invalid DXIL program header in container.");
                return result;
            }
            // PSV0: pipeline state validation runtime info + serialized ViewID state.
            it = std::find_if(begin(pContainer), end(pContainer),
                              DxilPartIsType(DFCC_PipelineStateValidation));
            if (it != end(pContainer)) {
                PrintPipelineStateValidationRuntimeInfo(
                    GetDxilPartData(*it), (*it)->PartSize,
                    GetVersionShaderType(pProgramHeader->ProgramVersion), stream,
                    /*comment*/ ";");
            }
            // RDAT: subobject tables for lib_6_* libraries.
            it = std::find_if(begin(pContainer), end(pContainer),
                              DxilPartIsType(DFCC_RuntimeData));
            if (it != end(pContainer)) { pRDATPart = *it; }

            GetDxilProgramBitcode(pProgramHeader, &pIL, &pILLength);

            // STAT: body-stripped reflection module, if the DXIL part was stripped.
            it = std::find_if(begin(pContainer), end(pContainer),
                              DxilPartIsType(DFCC_ShaderStatistics));
            if (it != end(pContainer)) {
                const DxilProgramHeader *pReflectionProgramHeader =
                    reinterpret_cast<const DxilProgramHeader *>(
                        GetDxilPartData(*it));
                if (IsValidDxilProgramHeader(pReflectionProgramHeader,
                                             (*it)->PartSize)) {
                    GetDxilProgramBitcode(pReflectionProgramHeader, &pReflectionIL,
                                          &pReflectionILLength);
                }
            }
        } else {
            // ---- standalone DxilProgramHeader -----------------------------
            const DxilProgramHeader *pProgramHeader =
                reinterpret_cast<const DxilProgramHeader *>(pIL);
            if (IsValidDxilProgramHeader(pProgramHeader, pILLength)) {
                GetDxilProgramBitcode(pProgramHeader, &pIL, &pILLength);
            }
            // Otherwise the buffer is treated as raw LLVM 3.7 bitcode.
        }

        // ---- bitcode deserialization --------------------------------------
        std::string diag_text;
        llvm::LLVMContext llvmContext;
        std::unique_ptr<llvm::Module> pModule{
            dxilutil::LoadModuleFromBitcode(llvm::StringRef{pIL, pILLength},
                                            llvmContext, diag_text)};
        if (!diag_text.empty()) {
            append_text_diag(result.diagnostics, DiagnosticSeverity::Error, diag_text);
            diag_text.clear();
        }
        if (pModule == nullptr) {
            append_diag(result.diagnostics, DiagnosticSeverity::Error,
                        "Failed to deserialize the DXIL bitcode module.");
            return result;
        }
        std::unique_ptr<llvm::Module> pReflectionModule;
        if (pReflectionIL != nullptr && pReflectionILLength != 0u) {
            pReflectionModule =
                dxilutil::LoadModuleFromBitcode(
                    llvm::StringRef{pReflectionIL, pReflectionILLength},
                    llvmContext, diag_text);
            if (!diag_text.empty()) {
                append_text_diag(result.diagnostics, DiagnosticSeverity::Warning,
                                 diag_text);
                diag_text.clear();
            }
            if (pReflectionModule == nullptr) {
                append_diag(result.diagnostics, DiagnosticSeverity::Error,
                            "Failed to deserialize the STAT reflection bitcode module.");
                return result;
            }
        }

        // ---- DxilModule reconstruction and metadata comments ---------------
        if (pModule->getNamedMetadata("dx.version")) {
            DxilModule &dxilModule = pModule->GetOrCreateDxilModule();
            DxilModule &dxilReflectionModule =
                pReflectionModule.get() ? pReflectionModule->GetOrCreateDxilModule()
                                        : dxilModule;
            if (!dxilModule.GetShaderModel()->IsLib()) {
                PrintDxilSignature("Input", dxilModule.GetInputSignature(), stream,
                                   /*comment*/ ";");
                if (dxilModule.GetShaderModel()->IsMS()) {
                    PrintDxilSignature("Vertex Output", dxilModule.GetOutputSignature(),
                                       stream, /*comment*/ ";");
                    PrintDxilSignature("Primitive Output",
                                       dxilModule.GetPatchConstOrPrimSignature(),
                                       stream, /*comment*/ ";");
                } else {
                    PrintDxilSignature("Output", dxilModule.GetOutputSignature(),
                                       stream, /*comment*/ ";");
                    PrintDxilSignature("Patch Constant",
                                       dxilModule.GetPatchConstOrPrimSignature(),
                                       stream, /*comment*/ ";");
                }
            }
            PrintBufferDefinitions(dxilReflectionModule, stream, /*comment*/ ";");
            PrintResourceBindings(dxilReflectionModule, stream, /*comment*/ ";");
            PrintViewIdState(dxilReflectionModule, stream, /*comment*/ ";");
            if (pRDATPart != nullptr) {
                RDAT::DxilRuntimeData runtimeData(GetDxilPartData(pRDATPart),
                                                  pRDATPart->PartSize);
                // TODO: print the remaining RDAT tables.
                if (runtimeData.GetSubobjectTable()) {
                    dxilModule.ResetSubobjects(new DxilSubobjects());
                    if (!LoadSubobjectsFromRDAT(*dxilModule.GetSubobjects(),
                                                runtimeData)) {
                        stream << "; error occurred while loading Subobjects from RDAT.\n";
                    }
                }
            }
            if (dxilModule.GetSubobjects()) {
                PrintSubobjects(*dxilModule.GetSubobjects(), stream, /*comment*/ ";");
            }
        }

        // ---- annotated module dump -----------------------------------------
        DxcAssemblyAnnotationWriter w;
        pModule->print(stream, &w);
        stream.flush();

        result.text = luisa::string{annotated.data(), annotated.size()};
        result.succeeded = true;
        LUISA_VERBOSE("dxil: disassembled {} bytes into {} text bytes.",
                      container_or_bitcode_bytes.size(), result.text.size());
        return result;
    } catch (const hlsl::Exception &e) {
        append_hr_error(result.diagnostics, "DXIL disassembly failed", e.hr);
        if (!e.msg.empty()) {
            append_diag(result.diagnostics, DiagnosticSeverity::Error,
                        view_of(e.msg.c_str()));
        }
        result.succeeded = false;
        return result;
    } catch (const std::exception &e) {
        append_diag(result.diagnostics, DiagnosticSeverity::Error,
                    "DXIL disassembly failed: ");
        append_diag(result.diagnostics, DiagnosticSeverity::Error, view_of(e.what()));
        result.succeeded = false;
        return result;
    } catch (...) {
        append_diag(result.diagnostics, DiagnosticSeverity::Error,
                    "DXIL disassembly failed with an unknown native exception.");
        result.succeeded = false;
        return result;
    }
}

}// namespace luisa::dxil::detail
'''

OUT.write_text(HEADER + PRAGMA_PUSH + helpers + PRAGMA_POP + FOOTER,
                encoding="utf-8", newline="\n")
text = OUT.read_text(encoding="utf-8")
print("wrote", OUT, len(text.splitlines()), "lines")
for token in ("throw", "rethrow_exception", "throw_with_nested", "__cxa_throw",
              "_CxxThrowException", "throws", "IFT(", "IFR(", "DxilPDB", "pdb::"):
    if re.search(r"\b%s" % re.escape(token), text) or token in text:
        print("FORBIDDEN TOKEN PRESENT:", token)