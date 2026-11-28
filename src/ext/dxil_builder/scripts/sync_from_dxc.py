#!/usr/bin/env python3
"""sync_from_dxc.py - reproducible Phase-0 extraction of the DXC / LLVM 3.7 subset.

Copies the exact file manifest of

    src/ext/dxil_builder/plans/02_dxc_source_extraction_map.md   (section 3)
    src/ext/dxil_builder/plans/04_cross_platform_windows_linux.md
    src/ext/dxil_builder/plans/05_build_system_xmake_cmake.md

from a pinned DXC checkout into ``src/ext/dxil_builder/vendor/``, refreshes the
pre-generated artifacts in ``config/llvm/IR/Intrinsics.gen`` and
``generated/*.inc``, and regenerates the canonical source lists consumed by both
build systems (``sources.cmake`` + ``sources.lua``).

Design rules
------------
* **Zero modifications of upstream text.** This script only copies. Every
  surgical patch lives in ``patches/`` and is applied by the *next* step, so a
  re-run of this script always yields pristine upstream bytes.
* **Zero external dependencies** in vendor/: no zlib, no DIA SDK, no ATL, no
  ETW, no miniz, no libedit/terminfo (see 02 §"Completely Dropped", 04 §2-3).
* **Fail loudly.** Every manifest entry is verified to exist in the DXC tree
  *before* anything is copied; all discrepancies are reported in one shot.
* **Deterministic.** ``vendor/`` is wiped and rebuilt; generated files are
  written with LF endings; a SHA-256 fingerprint of the whole manifest is
  printed so drift is visible in review.

Usage
-----
    python scripts/sync_from_dxc.py --dxc-root D:/DirectXShaderCompiler
    python scripts/sync_from_dxc.py --dxc-root D:/DirectXShaderCompiler --skip-commit-check
    python scripts/sync_from_dxc.py --dxc-root D:/DirectXShaderCompiler --verbose
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Pinned upstream
# ---------------------------------------------------------------------------

PINNED_COMMIT = "77269088d416f92c0cd51d180020a9e2f62159c6"
PINNED_COMMIT_NOTE = "DXC 1.8 (2024-05), LLVM 3.7/DXIL 1.8 - see plans/workflow.md"

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent                     # src/ext/dxil_builder
VENDOR_DIR = PROJECT_DIR / "vendor"
CONFIG_DIR = PROJECT_DIR / "config"
GENERATED_DIR = PROJECT_DIR / "generated"
SOURCES_CMAKE = PROJECT_DIR / "sources.cmake"
SOURCES_LUA = PROJECT_DIR / "sources.lua"
PATCH_DIR = PROJECT_DIR / "patches"

# Extensions that are treated as "private headers" when harvesting the internal
# include surface of the vendored lib/ subdirectories.
HEADER_EXTS = {".h", ".hpp", ".inc", ".inl", ".def", ".td"}

# Build-system clutter that must never enter vendor/.
CLUTTER_NAMES = {
    "CMakeLists.txt",
    "LLVMBuild.txt",
    "Makefile",
    "makefile",
    "module.modulemap",
    "module.modulemap.build",
    "__pycache__",
    ".git",
    "README.txt",
    "README.txt.system",
    "COPYRIGHT.regex",
}

# ===========================================================================
# 1. include/dxc  (02 §3.7 "All needed headers from include/dxc/")
# ===========================================================================

# Whole subdirectories of include/dxc/ that are kept verbatim (minus clutter).
INCLUDE_DXC_TREES = [
    "DXIL",
    "DxcBindingTable",
    "DxilContainer",
    "DxilHash",
    "DxilRootSignature",
    "DxilValidation",
    "HLSL",
    "Support",
]

# Individual top-level include/dxc/ headers.
INCLUDE_DXC_FILES = [
    "WinAdapter.h",
    "HlslIntrinsicOp.h",
    "dxcapi.h",
    "dxcapi.internal.h",
    "dxcerrors.h",
    "dxctools.h",
]

# Directories of include/dxc/ that are explicitly dropped (02 §2).
#   DxilDia / DxilPdbInfo / DxilCompression / DxilPIXPasses / DxrFallback /
#   Tracing / Test  -> DIA, PDB+miniz, PIX instrumentation, DXR fallback, ETW.
INCLUDE_DXC_DROPPED_DIRS = [
    "DxilDia",
    "DxilPdbInfo",
    "DxilCompression",
    "DxilPIXPasses",
    "DxrFallback",
    "Tracing",
    "Test",
    "WslStubCompat",
]

# ===========================================================================
# 2. include/llvm, include/llvm-c
# ===========================================================================

INCLUDE_LLVM_TREES = [
    "llvm/ADT",
    "llvm/Analysis",
    "llvm/Bitcode",
    "llvm/DebugInfo",
    "llvm/IR",
    "llvm/Support",
    "llvm/Target",
    "llvm/Transforms",
    "llvm/llvm_assert",
]

INCLUDE_LLVM_FILES = [
    "llvm/InitializePasses.h",
    "llvm/Pass.h",
    "llvm/PassAnalysisSupport.h",
    "llvm/PassInfo.h",
    "llvm/PassRegistry.h",
    "llvm/PassSupport.h",
]

# llvm/Config is provided by config/llvm/Config/ (portable, hand audited), so the
# upstream templates are never copied. Only the generated *.def dispatch tables
# are mirrored from the DXC build tree (they are 3-line macro lists).
INCLUDE_LLVM_EXCLUDE_FILES = [
    "llvm/Support/DataTypes.h.in",
    "llvm/Support/DataTypes.h.cmake",
]

# DIA SDK headers: dropped together with DxilDia / DxilPdbInfo (04 §1.1).
INCLUDE_LLVM_EXCLUDE_TREES = [
    "llvm/DebugInfo/PDB/DIA",
]

INCLUDE_LLVM_C_FILES = [
    "llvm-c/Analysis.h",
    "llvm-c/BitReader.h",
    "llvm-c/BitWriter.h",
    "llvm-c/Core.h",
    "llvm-c/Initialization.h",
    "llvm-c/Support.h",
]

INCLUDE_LLVM_C_TREES = [
    "llvm-c/Transforms",
]

# ---------------------------------------------------------------------------
# Compile-closure headers (NOT listed in 02 §3, verified necessary)
# ---------------------------------------------------------------------------
# 02 §2 prunes lib/CodeGen and lib/MC wholesale, but four KEEP-listed
# translation units still include a small set of *public* LLVM 3.7 headers from
# those very subtrees:
#
#   lib/IR/Function.cpp              -> llvm/CodeGen/ValueTypes.h
#   lib/IR/ValueTypes.cpp            -> llvm/CodeGen/ValueTypes.h
#   lib/HLSL/DxilTargetLowering.cpp  -> TargetLowering.h -> SelectionDAGNodes.h, ...
#   lib/HLSL/DxilTargetTransformInfo.cpp -> llvm/CodeGen/BasicTTIImpl.h
#
# This list is the exact transitive closure of quoted #includes reachable from
# those TUs (BFS over <dxc-root>/include), i.e. it is minimal: no CodeGen/MC
# *.cpp is pulled in, only headers, so build time and symbol count are
# unaffected. 02 §1's "lib/CodeGen, lib/MC, lib/Target" drop refers to the
# machine-code backend implementation, which stays dropped.
COMPILE_CLOSURE_LLVM_HEADERS = [
    "llvm-c/Target.h",
    "llvm-c/TargetMachine.h",
    "llvm/CodeGen/BasicTTIImpl.h",
    "llvm/CodeGen/DAGCombine.h",
    "llvm/CodeGen/ISDOpcodes.h",
    "llvm/CodeGen/MachineMemOperand.h",
    "llvm/CodeGen/MachineValueType.h",
    "llvm/CodeGen/PBQPRAConstraint.h",
    "llvm/CodeGen/PseudoSourceValue.h",
    "llvm/CodeGen/RuntimeLibcalls.h",
    "llvm/CodeGen/SelectionDAGNodes.h",
    "llvm/CodeGen/ValueTypes.h",
    "llvm/MC/MCInstrItineraries.h",
    "llvm/MC/MCRegisterInfo.h",
    "llvm/MC/MCSchedule.h",
    "llvm/MC/MCSubtargetInfo.h",
    "llvm/MC/MCTargetOptions.h",
    "llvm/MC/SubtargetFeature.h",
]

# ---------------------------------------------------------------------------
# Documented deviations from the 02 §3 KEEP list (verified, not guessed)
# ---------------------------------------------------------------------------
# Each entry is a file 02 §3 says to KEEP that cannot survive in a
# Linux-portable, zero-external-dependency subset. They are NOT copied; the
# reason is printed in the summary so the deviation is always visible.
PRUNED_DEVIATIONS: dict[str, str] = {
    "DxilContainer/RDATDumper.cpp": (
        "02 §3.3 KEEP list entry. It is a test-only RDAT pretty-printer that no "
        "file in the subset references (hlsl::dump::DumpRuntimeData has zero "
        "callers here) and it hard-requires dxc/Test/DumpContext.h -> "
        "dxc/Support/D3DReflection.h -> <d3d12shader.h>, which DXC satisfies "
        "from the external/DirectX-Headers git submodule (+ dxc/WslStubCompat "
        "COM stubs). That is a Windows-only external dependency and drags in "
        "exactly the D3D12-reflection/Test stack that 02 §2 prunes, so it "
        "contradicts the 'vendor/ has zero external deps' + Linux goals of "
        "02/04. Re-enable by adding it back to SUBSYSTEM_SOURCES['container'] "
        "plus the three dxc/Test headers and external/DirectX-Headers."
    ),
}

# ---------------------------------------------------------------------------
# Documented additions to the 02 §3 PRUNE list (verified by link audit)
# ---------------------------------------------------------------------------
# Each entry is a file 02 §3.7 lists as PRUNED, yet a *kept* translation unit
# still references a definition that only that file provides. They are small,
# dependency-free and must be compiled, otherwise the core archive has
# unresolved symbols (verified with a full MSVC compile + `link /DLL /NOENTRY`
# audit; the patch set in plans/02 §4 does not cover these).
KEPT_ADDITIONS: dict[str, str] = {
    "Support/Options.cpp": (
        "02 §3.7 PRUNE list entry (33 LOC). llvm::OptionRegistry is what "
        "Transforms/Scalar/Scalarizer.cpp (KEEP) needs through "
        "INITIALIZE_PASS_WITH_OPTIONS + LLVMContext::getOption<T, Class, Slot>; "
        "without it the Scalarizer pass cannot link."
    ),
    "Support/Locale.cpp": (
        "02 §3.7 PRUNE list entry (32 LOC). llvm::sys::locale::columnWidth is "
        "called by lib/Support/SourceMgr.cpp (KEEP) to align fix-it diagnostics; "
        "on Windows it is a plain byte count and on Linux it uses "
        "Support/Unicode.cpp (already KEEP), so it adds no new dependency."
    ),
    "Support/TargetParser.cpp": (
        "02 §3.7 PRUNE list entry (603 LOC of ARM arch tables). "
        "llvm::ARMTargetParser::parseArch*/getCanonicalArchName are called by "
        "lib/Support/Triple.cpp (KEEP) from parseARMArch/parseSubArch/"
        "getARMCPUForArch; Triple is instantiated by the DXIL container/validation "
        "code, so the tables are required for a clean link. No CPU codegen is "
        "pulled in (headers only)."
    ),
}

# ===========================================================================
# 3. Compiled sources  (02 §3.1 - §3.7, exact KEEP lists)
# ===========================================================================
# Paths are relative to <dxc-root>/lib/ . They are copied to
# <project>/vendor/lib/<same path> and listed as "vendor/lib/<same path>".

SUBSYSTEM_SOURCES: dict[str, list[str]] = {
    # -- 02 §3.7 Support: core ADT/math/streams/hashing/OS primitives ---------
    "support": [
        "Support/APFloat.cpp",
        "Support/APInt.cpp",
        "Support/APSInt.cpp",
        "Support/Allocator.cpp",
        "Support/Atomic.cpp",
        "Support/BlockFrequency.cpp",
        "Support/BranchProbability.cpp",
        "Support/CommandLine.cpp",
        "Support/ConvertUTF.c",
        "Support/ConvertUTFWrapper.cpp",
        "Support/DataExtractor.cpp",
        "Support/DataStream.cpp",
        "Support/Debug.cpp",
        "Support/Dwarf.cpp",
        "Support/Errno.cpp",
        "Support/ErrorHandling.cpp",
        "Support/FoldingSet.cpp",
        "Support/FormattedStream.cpp",
        "Support/Hashing.cpp",
        "Support/Host.cpp",
        "Support/IntEqClasses.cpp",
        "Support/IntervalMap.cpp",
        "Support/IntrusiveRefCntPtr.cpp",
        "Support/LEB128.cpp",
        "Support/MSFileSystemBasic.cpp",
        "Support/ManagedStatic.cpp",
        "Support/MathExtras.cpp",
        # 02 §3.7 PRUNE-list additions - see KEPT_ADDITIONS.
        "Support/Locale.cpp",
        "Support/MD5.cpp",
        "Support/Memory.cpp",
        "Support/MemoryBuffer.cpp",
        "Support/MemoryObject.cpp",
        "Support/Mutex.cpp",
        # 02 §3.7 PRUNE-list additions - see KEPT_ADDITIONS.
        "Support/Options.cpp",
        "Support/Path.cpp",
        "Support/PrettyStackTrace.cpp",
        "Support/Process.cpp",
        # IR/Module.cpp::createRNG() instantiates RandomNumberGenerator.
        "Support/RandomNumberGenerator.cpp",
        "Support/RWMutex.cpp",
        "Support/Regex.cpp",
        "Support/ScaledNumber.cpp",
        "Support/Signals.cpp",
        "Support/SmallPtrSet.cpp",
        "Support/SmallVector.cpp",
        "Support/SourceMgr.cpp",
        "Support/Statistic.cpp",
        "Support/StreamingMemoryObject.cpp",
        "Support/StringExtras.cpp",
        "Support/StringMap.cpp",
        "Support/StringPool.cpp",
        "Support/StringRef.cpp",
        "Support/StringSaver.cpp",
        # 02 §3.7 PRUNE-list addition - see KEPT_ADDITIONS (Triple.cpp needs the
        # llvm::ARMTargetParser arch tables).
        "Support/TargetParser.cpp",
        "Support/ThreadLocal.cpp",
        "Support/Threading.cpp",
        # LegacyPassManager.cpp / DxilContainerAssembler.cpp (and others) use
        # llvm::TimeTraceScope from llvm/Support/TimeProfiler.h.
        "Support/TimeProfiler.cpp",
        "Support/TimeValue.cpp",
        "Support/Timer.cpp",
        "Support/Triple.cpp",
        "Support/Twine.cpp",
        "Support/Unicode.cpp",
        "Support/Valgrind.cpp",
        "Support/assert.cpp",
        "Support/raw_os_ostream.cpp",
        "Support/raw_ostream.cpp",
        # regex engine (Regex.cpp pulls these in)
        "Support/regcomp.c",
        "Support/regerror.c",
        "Support/regexec.c",
        "Support/regfree.c",
        "Support/regmalloc.cpp",
        "Support/regstrlcpy.c",
    ],
    # -- 02 §3.4 MSSupport: in-memory MSFileSystem ----------------------------
    "mssupport": [
        "MSSupport/MSFileSystemImpl.cpp",
    ],
    # -- 02 §3.4 DxcSupport (no HLSLOptions / dxcapi.use / dxcapi.extval) ----
    "dxcsupport": [
        "DxcSupport/dxcmem.cpp",
        "DxcSupport/FileIOHelper.cpp",
        "DxcSupport/Global.cpp",
        "DxcSupport/Unicode.cpp",
        "DxcSupport/WinAdapter.cpp",
        "DxcSupport/WinFunctions.cpp",
        "DxcSupport/WinIncludes.cpp",
    ],
    # -- 02 §3.5 LLVMCore (44 of 48: Core.cpp + GCOV.cpp pruned) -------------
    "ir": [
        "IR/AsmWriter.cpp",
        "IR/Attributes.cpp",
        "IR/AutoUpgrade.cpp",
        "IR/BasicBlock.cpp",
        "IR/Comdat.cpp",
        "IR/ConstantFold.cpp",
        "IR/ConstantRange.cpp",
        "IR/Constants.cpp",
        "IR/DIBuilder.cpp",
        "IR/DataLayout.cpp",
        "IR/DebugInfo.cpp",
        "IR/DebugInfoMetadata.cpp",
        "IR/DebugLoc.cpp",
        "IR/DiagnosticInfo.cpp",
        "IR/DiagnosticPrinter.cpp",
        "IR/Dominators.cpp",
        "IR/Function.cpp",
        "IR/GVMaterializer.cpp",
        "IR/Globals.cpp",
        "IR/IRBuilder.cpp",
        "IR/IRPrintingPasses.cpp",
        "IR/InlineAsm.cpp",
        "IR/Instruction.cpp",
        "IR/Instructions.cpp",
        "IR/IntrinsicInst.cpp",
        "IR/LLVMContext.cpp",
        "IR/LLVMContextImpl.cpp",
        "IR/LegacyPassManager.cpp",
        "IR/MDBuilder.cpp",
        "IR/Mangler.cpp",
        "IR/Metadata.cpp",
        "IR/MetadataTracking.cpp",
        "IR/Module.cpp",
        "IR/Operator.cpp",
        "IR/Pass.cpp",
        "IR/PassManager.cpp",
        "IR/PassRegistry.cpp",
        "IR/Statepoint.cpp",
        "IR/Type.cpp",
        "IR/TypeFinder.cpp",
        "IR/Use.cpp",
        "IR/User.cpp",
        "IR/Value.cpp",
        "IR/ValueSymbolTable.cpp",
        "IR/ValueTypes.cpp",
        "IR/Verifier.cpp",
    ],
    # -- 02 §3.5 LLVMBitWriter + LLVMBitReader -------------------------------
    "bitcode": [
        "Bitcode/Writer/BitcodeWriter.cpp",
        "Bitcode/Writer/BitcodeWriterPass.cpp",
        "Bitcode/Writer/ValueEnumerator.cpp",
        "Bitcode/Reader/BitcodeReader.cpp",
        "Bitcode/Reader/BitstreamReader.cpp",
    ],
    # -- 02 §3.7 LLVMAnalysis (+ IPA) ----------------------------------------
    "analysis": [
        "Analysis/AliasAnalysis.cpp",
        "Analysis/AliasSetTracker.cpp",
        "Analysis/Analysis.cpp",
        "Analysis/AssumptionCache.cpp",
        "Analysis/BasicAliasAnalysis.cpp",
        "Analysis/BlockFrequencyInfo.cpp",
        # BlockFrequencyInfo.cpp is implemented on top of BlockFrequencyInfoImpl.h
        # and needs the out-of-line members of BlockFrequencyInfoImpl.cpp.
        "Analysis/BlockFrequencyInfoImpl.cpp",
        "Analysis/BranchProbabilityInfo.cpp",
        "Analysis/CFG.cpp",
        "Analysis/CGSCCPassManager.cpp",
        "Analysis/CaptureTracking.cpp",
        "Analysis/CodeMetrics.cpp",
        "Analysis/ConstantFolding.cpp",
        "Analysis/CycleAnalysis.cpp",
        "Analysis/Delinearization.cpp",
        "Analysis/DependenceAnalysis.cpp",
        "Analysis/DivergenceAnalysis.cpp",
        "Analysis/DominanceFrontier.cpp",
        "Analysis/DxilConstantFolding.cpp",
        "Analysis/DxilConstantFoldingExt.cpp",
        "Analysis/DxilSimplify.cpp",
        "Analysis/DxilValueCache.cpp",
        "Analysis/IVUsers.cpp",
        "Analysis/InstructionSimplify.cpp",
        "Analysis/IteratedDominanceFrontier.cpp",
        "Analysis/LazyCallGraph.cpp",
        "Analysis/LazyValueInfo.cpp",
        "Analysis/LibCallAliasAnalysis.cpp",
        "Analysis/LibCallSemantics.cpp",
        "Analysis/Loads.cpp",
        "Analysis/LoopAccessAnalysis.cpp",
        "Analysis/LoopInfo.cpp",
        "Analysis/LoopPass.cpp",
        "Analysis/MemoryBuiltins.cpp",
        "Analysis/MemoryDependenceAnalysis.cpp",
        "Analysis/MemoryLocation.cpp",
        "Analysis/MemorySSA.cpp",
        "Analysis/MemorySSAUpdater.cpp",
        "Analysis/NoAliasAnalysis.cpp",
        "Analysis/PHITransAddr.cpp",
        "Analysis/PostDominators.cpp",
        "Analysis/PtrUseVisitor.cpp",
        "Analysis/ReducibilityAnalysis.cpp",
        # RegionPass.cpp (kept) drives the RegionInfo analysis; LLVM 3.7 spells
        # the implementation file in lower case, and Analysis.cpp initialises
        # RegionInfoPass, so regioninfo.cpp is part of the KEEP set.
        "Analysis/RegionPass.cpp",
        "Analysis/regioninfo.cpp",
        "Analysis/ScalarEvolution.cpp",
        "Analysis/ScalarEvolutionAliasAnalysis.cpp",
        "Analysis/ScalarEvolutionExpander.cpp",
        "Analysis/ScalarEvolutionNormalization.cpp",
        "Analysis/ScopedNoAliasAA.cpp",
        "Analysis/SparsePropagation.cpp",
        "Analysis/TargetLibraryInfo.cpp",
        "Analysis/TargetTransformInfo.cpp",
        "Analysis/TypeBasedAliasAnalysis.cpp",
        "Analysis/ValueTracking.cpp",
        "Analysis/VectorUtils.cpp",
        "Analysis/VectorUtils2.cpp",
        # IPA
        "Analysis/IPA/CallGraph.cpp",
        "Analysis/IPA/CallGraphSCCPass.cpp",
        "Analysis/IPA/GlobalsModRef.cpp",
        "Analysis/IPA/IPA.cpp",
        "Analysis/IPA/InlineCost.cpp",
    ],
    # -- 02 §3.6 LLVMTransformUtils (31 of 40) -------------------------------
    "transforms_utils": [
        "Transforms/Utils/BasicBlockUtils.cpp",
        "Transforms/Utils/BreakCriticalEdges.cpp",
        "Transforms/Utils/BuildLibCalls.cpp",
        "Transforms/Utils/CloneFunction.cpp",
        "Transforms/Utils/CloneModule.cpp",
        "Transforms/Utils/CmpInstAnalysis.cpp",
        "Transforms/Utils/CodeExtractor.cpp",
        "Transforms/Utils/CtorUtils.cpp",
        "Transforms/Utils/DemoteRegToStack.cpp",
        "Transforms/Utils/FlattenCFG.cpp",
        "Transforms/Utils/GlobalStatus.cpp",
        "Transforms/Utils/InlineFunction.cpp",
        "Transforms/Utils/LCSSA.cpp",
        "Transforms/Utils/Local.cpp",
        "Transforms/Utils/LoopSimplify.cpp",
        "Transforms/Utils/LoopSimplifyId.cpp",
        "Transforms/Utils/LoopUnroll.cpp",
        "Transforms/Utils/LoopUnrollRuntime.cpp",
        "Transforms/Utils/LoopUtils.cpp",
        "Transforms/Utils/LowerSwitch.cpp",
        "Transforms/Utils/Mem2Reg.cpp",
        "Transforms/Utils/ModuleUtils.cpp",
        "Transforms/Utils/PromoteMemoryToRegister.cpp",
        "Transforms/Utils/SSAUpdater.cpp",
        "Transforms/Utils/SimplifyCFG.cpp",
        "Transforms/Utils/SimplifyIndVar.cpp",
        "Transforms/Utils/SimplifyInstructions.cpp",
        "Transforms/Utils/SimplifyLibCalls.cpp",
        "Transforms/Utils/UnifyFunctionExitNodes.cpp",
        "Transforms/Utils/Utils.cpp",
        "Transforms/Utils/ValueMapper.cpp",
    ],
    # -- 02 §3.6 LLVMInstCombine (13 of 13) ----------------------------------
    "transforms_instcombine": [
        "Transforms/InstCombine/InstCombineAddSub.cpp",
        "Transforms/InstCombine/InstCombineAndOrXor.cpp",
        "Transforms/InstCombine/InstCombineCalls.cpp",
        "Transforms/InstCombine/InstCombineCasts.cpp",
        "Transforms/InstCombine/InstCombineCompares.cpp",
        "Transforms/InstCombine/InstCombineLoadStoreAlloca.cpp",
        "Transforms/InstCombine/InstCombineMulDivRem.cpp",
        "Transforms/InstCombine/InstCombinePHI.cpp",
        "Transforms/InstCombine/InstCombineSelect.cpp",
        "Transforms/InstCombine/InstCombineShifts.cpp",
        "Transforms/InstCombine/InstCombineSimplifyDemanded.cpp",
        "Transforms/InstCombine/InstCombineVectorOps.cpp",
        "Transforms/InstCombine/InstructionCombining.cpp",
    ],
    # -- 02 §3.6 LLVMScalarOpts (45 of 71) -----------------------------------
    "transforms_scalar": [
        "Transforms/Scalar/ADCE.cpp",
        "Transforms/Scalar/AlignmentFromAssumptions.cpp",
        "Transforms/Scalar/BDCE.cpp",
        "Transforms/Scalar/ConstantProp.cpp",
        "Transforms/Scalar/CorrelatedValuePropagation.cpp",
        "Transforms/Scalar/DCE.cpp",
        "Transforms/Scalar/DeadStoreElimination.cpp",
        "Transforms/Scalar/DxilConditionalMem2Reg.cpp",
        "Transforms/Scalar/DxilEliminateVector.cpp",
        "Transforms/Scalar/DxilEraseDeadRegion.cpp",
        "Transforms/Scalar/DxilFixConstArrayInitializer.cpp",
        "Transforms/Scalar/DxilLoopUnroll.cpp",
        "Transforms/Scalar/DxilRemoveDeadBlocks.cpp",
        "Transforms/Scalar/DxilRemoveUnstructuredLoopExits.cpp",
        "Transforms/Scalar/EarlyCSE.cpp",
        "Transforms/Scalar/Float2Int.cpp",
        "Transforms/Scalar/GVN.cpp",
        "Transforms/Scalar/GVNHoist.cpp",
        "Transforms/Scalar/HoistConstantArray.cpp",
        "Transforms/Scalar/IndVarSimplify.cpp",
        "Transforms/Scalar/InferAddressSpaces.cpp",
        "Transforms/Scalar/InferAlignment.cpp",
        "Transforms/Scalar/JumpThreading.cpp",
        "Transforms/Scalar/LICM.cpp",
        "Transforms/Scalar/LoadCombine.cpp",
        "Transforms/Scalar/LoopDeletion.cpp",
        "Transforms/Scalar/LoopInterchange.cpp",
        "Transforms/Scalar/LoopRerollPass.cpp",
        "Transforms/Scalar/LoopRotation.cpp",
        "Transforms/Scalar/LoopUnrollPass.cpp",
        "Transforms/Scalar/LowerConstantIntrinsics.cpp",
        "Transforms/Scalar/LowerExpectIntrinsic.cpp",
        "Transforms/Scalar/LowerTypePasses.cpp",
        "Transforms/Scalar/MergedLoadStoreMotion.cpp",
        "Transforms/Scalar/Reassociate.cpp",
        "Transforms/Scalar/Reg2Mem.cpp",
        "Transforms/Scalar/Reg2MemHLSL.cpp",
        "Transforms/Scalar/SCCP.cpp",
        "Transforms/Scalar/SROA.cpp",
        "Transforms/Scalar/Scalar.cpp",
        "Transforms/Scalar/ScalarReplAggregates.cpp",
        "Transforms/Scalar/Scalarizer.cpp",
        "Transforms/Scalar/SimplifyCFGPass.cpp",
        "Transforms/Scalar/StructurizeCFG.cpp",
    ],
    # -- 02 §3.6 LLVMipo (19 of 27) ------------------------------------------
    "transforms_ipo": [
        "Transforms/IPO/Attributor.cpp",
        "Transforms/IPO/AttributorAttributes.cpp",
        "Transforms/IPO/BarrierNoopPass.cpp",
        "Transforms/IPO/CalledValuePropagation.cpp",
        "Transforms/IPO/ConstantMerge.cpp",
        "Transforms/IPO/DeadArgumentElimination.cpp",
        "Transforms/IPO/ElimAvailExtern.cpp",
        "Transforms/IPO/FunctionAttrs.cpp",
        "Transforms/IPO/FunctionSpecialization.cpp",
        "Transforms/IPO/GlobalDCE.cpp",
        "Transforms/IPO/GlobalOpt.cpp",
        "Transforms/IPO/IPConstantPropagation.cpp",
        "Transforms/IPO/IPO.cpp",
        "Transforms/IPO/InlineAlways.cpp",
        "Transforms/IPO/InlineSimple.cpp",
        "Transforms/IPO/Inliner.cpp",
        "Transforms/IPO/MergeFunctions.cpp",
        "Transforms/IPO/PruneEH.cpp",
        "Transforms/IPO/StripDeadPrototypes.cpp",
    ],
    # -- 02 §3.1 LLVMDXIL (23 of 24: DxilPDB.cpp pruned) ---------------------
    "dxil": [
        "DXIL/DxilCBuffer.cpp",
        "DXIL/DxilCompType.cpp",
        "DXIL/DxilCounters.cpp",
        "DXIL/DxilInterpolationMode.cpp",
        "DXIL/DxilMetadataHelper.cpp",
        "DXIL/DxilModule.cpp",
        "DXIL/DxilModuleHelper.cpp",
        "DXIL/DxilNodeProps.cpp",
        "DXIL/DxilOperations.cpp",
        "DXIL/DxilResource.cpp",
        "DXIL/DxilResourceBase.cpp",
        "DXIL/DxilResourceBinding.cpp",
        "DXIL/DxilResourceProperties.cpp",
        "DXIL/DxilSampler.cpp",
        "DXIL/DxilSemantic.cpp",
        "DXIL/DxilShaderFlags.cpp",
        "DXIL/DxilShaderModel.cpp",
        "DXIL/DxilSignature.cpp",
        "DXIL/DxilSignatureElement.cpp",
        "DXIL/DxilSubobject.cpp",
        "DXIL/DxilTypeSystem.cpp",
        "DXIL/DxilUtil.cpp",
        "DXIL/DxilUtilDbgInfoAndMisc.cpp",
    ],
    # -- 02 §3.2 lib/HLSL: post-DxilGenerationPass passes only ---------------
    "hlsl": [
        "HLSL/ComputeViewIdState.cpp",
        "HLSL/ComputeViewIdStateBuilder.cpp",
        "HLSL/ControlDependence.cpp",
        "HLSL/DxilAggressiveOptimize.cpp",
        "HLSL/DxilCondenseResources.cpp",
        "HLSL/DxilConvergent.cpp",
        "HLSL/DxilDeleteRedundantDebugValues.cpp",
        "HLSL/DxilEliminateOutputDynamicIndexing.cpp",
        "HLSL/DxilExpandTrigIntrinsics.cpp",
        "HLSL/DxilLegalizeSampleOffsetPass.cpp",
        "HLSL/DxilLoopDeletion.cpp",
        "HLSL/DxilNoOptLegalize.cpp",
        "HLSL/DxilNoops.cpp",
        "HLSL/DxilPackSignatureElement.cpp",
        "HLSL/DxilPoisonValues.cpp",
        "HLSL/DxilPrecisePropagatePass.cpp",
        "HLSL/DxilPreparePasses.cpp",
        "HLSL/DxilPromoteResourcePasses.cpp",
        "HLSL/DxilSimpleGVNHoist.cpp",
        "HLSL/DxilTargetLowering.cpp",
        "HLSL/DxilTargetTransformInfo.cpp",
        "HLSL/DxilTranslateRawBuffer.cpp",
        "HLSL/HLMatrixType.cpp",
        "HLSL/PauseResumePasses.cpp",
        "HLSL/WaveSensitivityAnalysis.cpp",
    ],
    # -- 02 §3.3 LLVMDxilContainer (8 of 11) ---------------------------------
    "container": [
        "DxilContainer/DxilContainer.cpp",
        "DxilContainer/DxilContainerAssembler.cpp",
        "DxilContainer/DxilContainerReader.cpp",
        "DxilContainer/DxilPipelineStateValidation.cpp",
        "DxilContainer/DxilRDATBuilder.cpp",
        "DxilContainer/DxilRuntimeReflection.cpp",
        # RDATDumper.cpp is intentionally absent - see PRUNED_DEVIATIONS.
        "DxilContainer/RDATDxilSubobjects.cpp",
    ],
    "hash": [
        "DxilHash/DxilHash.cpp",
    ],
    "rootsig": [
        "DxilRootSignature/DxilRootSignature.cpp",
        "DxilRootSignature/DxilRootSignatureConvert.cpp",
        "DxilRootSignature/DxilRootSignatureSerializer.cpp",
        "DxilRootSignature/DxilRootSignatureValidator.cpp",
    ],
    "validation": [
        "DxilValidation/DxilContainerValidation.cpp",
        "DxilValidation/DxilValidation.cpp",
        "DxilValidation/DxilValidationUtils.cpp",
    ],
    "bindingtable": [
        "DxcBindingTable/DxcBindingTable.cpp",
    ],
}

# Emission groups: these map 1:1 onto the link libraries of 02 §1 and onto the
# ${DXIL_BUILDER_*_SOURCES} variables consumed by the CMakeLists.txt / xmake.lua
# blueprints of 05 §3.2 / §4.2. The four Transforms sub-sets are merged into a
# single "transforms" library (LLVMTransformUtils + LLVMInstCombine +
# LLVMScalarOpts + LLVMipo are compiled as one target anyway).
EMIT_GROUPS: list[tuple[str, list[str]]] = [
    ("support", ["support"]),
    ("mssupport", ["mssupport"]),
    ("dxcsupport", ["dxcsupport"]),
    ("ir", ["ir"]),
    ("bitcode", ["bitcode"]),
    ("analysis", ["analysis"]),
    ("transforms", ["transforms_utils", "transforms_instcombine",
                    "transforms_scalar", "transforms_ipo"]),
    ("dxil", ["dxil"]),
    ("hlsl", ["hlsl"]),
    ("container", ["container"]),
    ("hash", ["hash"]),
    ("rootsig", ["rootsig"]),
    ("validation", ["validation"]),
    ("bindingtable", ["bindingtable"]),
]

# Files that must never appear in vendor/ (02 §2 / §3 PRUNE lists). Used as a
# post-copy guard so a manifest typo cannot silently drag a pruned file in.
FORBIDDEN_VENDOR_FILES = [
    "vendor/lib/DXIL/DxilPDB.cpp",
    "vendor/lib/HLSL/HLModule.cpp",
    "vendor/lib/HLSL/HLOperationLower.cpp",
    "vendor/lib/HLSL/HLOperationLowerExtension.cpp",
    "vendor/lib/HLSL/HLSignatureLower.cpp",
    "vendor/lib/HLSL/DxilGenerationPass.cpp",
    "vendor/lib/HLSL/DxilContainerReflection.cpp",
    "vendor/lib/HLSL/DxilLinker.cpp",
    "vendor/lib/DxilContainer/RDATDumper.cpp",  # see PRUNED_DEVIATIONS
    "vendor/lib/DxilContainer/D3DReflectionDumper.cpp",
    "vendor/lib/DxilContainer/D3DReflectionStrings.cpp",
    "vendor/lib/HLSL/DxcOptimizer.cpp",
    "vendor/lib/HLSL/HLUtil.cpp",
    "vendor/lib/HLSL/HLResource.cpp",
    "vendor/lib/HLSL/HLMetadataPasses.cpp",
    "vendor/lib/HLSL/HLPreprocess.cpp",
    "vendor/lib/HLSL/HLOperations.cpp",
    "vendor/lib/DxcSupport/HLSLOptions.cpp",
    "vendor/lib/DxcSupport/dxcapi.use.cpp",
    "vendor/lib/DxcSupport/dxcapi.extval.cpp",
    "vendor/lib/IR/Core.cpp",
    "vendor/lib/IR/GCOV.cpp",
    "vendor/lib/Analysis/Lint.cpp",
    "vendor/lib/Analysis/CFGPrinter.cpp",
    "vendor/lib/Analysis/Interval.cpp",
    "vendor/lib/Analysis/regionprinter.cpp",
    "vendor/lib/Support/Compression.cpp",
    "vendor/lib/Support/YAMLParser.cpp",
    "vendor/lib/Support/DynamicLibrary.cpp",
    "vendor/lib/Support/SpecialCaseList.cpp",
    "vendor/lib/Support/TargetRegistry.cpp",
    "vendor/lib/Transforms/Scalar/NewGVN.cpp",
    "vendor/lib/Transforms/Scalar/MemCpyOptimizer.cpp",
    "vendor/lib/Transforms/Scalar/ScalarReplAggregatesHLSL.cpp",
    "vendor/lib/Transforms/IPO/PassManagerBuilder.cpp",
    "vendor/lib/Transforms/IPO/Internalize.cpp",
    "vendor/lib/Transforms/Utils/IntegerDivision.cpp",
    "vendor/lib/Transforms/Utils/InstructionNamer.cpp",
    "vendor/lib/Bitcode/Writer/BitWriter.cpp",
    "vendor/lib/Bitcode/Reader/BitReader.cpp",
]

# Android/Windows support .inc.cpp that must exist as an *included header* and
# must never be compiled on its own (it is #included from Path.cpp).
HEADER_ONLY_INC_CPP = "vendor/lib/Support/Windows/MSFileSystem.inc.cpp"

# Pre-generated artifacts: (generator mode or None, source in build tree, dest).
GENERATED_ARTIFACTS = [
    ("DxilValidationInc", "build/Release/lib/DxilValidation/DxilValidation.inc",
     "generated/DxilValidation.inc"),
    ("DxilValidation", "build/Release/lib/DxilValidation/DxilValidationImpl.inc",
     "generated/DxilValidationImpl.inc"),
    ("DxcDisassembler", "build/Release/tools/clang/tools/dxcompiler/DxcDisassembler.inc",
     "generated/DxcDisassembler.inc"),
]

INTRINSICS_GEN_CANDIDATES = [
    "build/Release/include/llvm/IR/Intrinsics.gen",
    "build-wsl/include/llvm/IR/Intrinsics.gen",
]

# Optional mirror of the generated llvm/Config/*.def dispatch tables.
CONFIG_DEF_CANDIDATES = [
    "build/Release/include/llvm/Config/AsmParsers.def",
    "build/Release/include/llvm/Config/AsmPrinters.def",
    "build/Release/include/llvm/Config/Disassemblers.def",
    "build/Release/include/llvm/Config/Targets.def",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class SyncError(RuntimeError):
    pass


def log(msg: str = "") -> None:
    print(msg, flush=True)


def is_clutter(name: str) -> bool:
    return name in CLUTTER_NAMES or name.startswith(".")


def is_private_header(name: str) -> bool:
    lower = name.lower()
    if lower.endswith(".inc.cpp") or lower.endswith(".inc.h"):
        return True
    return Path(name).suffix.lower() in HEADER_EXTS


def walk_files(base: Path, exclude_trees: tuple[str, ...] = (),
               exclude_files: tuple[str, ...] = ()) -> list[Path]:
    """Recursively list regular files below ``base`` (sorted, clutter-free)."""
    out: list[Path] = []
    for root, dirs, files in os.walk(base):
        rel_root = Path(root).relative_to(base).as_posix()
        # prune excluded subtrees
        keep_dirs = []
        for d in sorted(dirs):
            rel = d if rel_root == "." else f"{rel_root}/{d}"
            if any(rel == t or rel.startswith(t + "/") for t in exclude_trees):
                continue
            if is_clutter(d):
                continue
            keep_dirs.append(d)
        dirs[:] = keep_dirs
        for f in sorted(files):
            rel = f if rel_root == "." else f"{rel_root}/{f}"
            if rel in exclude_files or is_clutter(f):
                continue
            out.append(Path(root) / f)
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_file(src: Path, dst: Path, copied: list[Path]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    copied.append(dst)


def run_git_head(dxc_root: Path) -> str | None:
    try:
        res = subprocess.run(
            ["git", "-C", str(dxc_root), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=False,
        )
    except FileNotFoundError:
        return None
    if res.returncode != 0:
        return None
    return res.stdout.strip()


def count_lines(path: Path) -> int:
    with path.open("rb") as f:
        return f.read().count(b"\n")


def apply_patches(patch_dir: Path) -> tuple[int, list[str]]:
    """Apply every patches/*.patch on top of the freshly synced vendor/ tree.

    Returns (applied_count, errors).  ``git apply -p1`` is used when available
    (it is byte-exact on CRLF files), with ``patch -p1`` as a fallback.
    """
    patches = sorted(patch_dir.glob("*.patch"))
    if not patches:
        return 0, [f"no *.patch files found in {patch_dir}"]
    errors: list[str] = []
    applied = 0
    for patch in patches:
        git_cmd = ["git", "-C", str(PROJECT_DIR), "apply", "--whitespace=nowarn",
                   "-p1", str(patch)]
        patch_cmd = ["patch", "-p1", "--forward", "--batch", "-i", str(patch)]
        ok = False
        detail = ""
        for cmd in (git_cmd, patch_cmd):
            try:
                res = subprocess.run(cmd, capture_output=True, text=True,
                                     cwd=str(PROJECT_DIR), check=False)
            except FileNotFoundError:
                detail = f"{cmd[0]}: not found"
                continue
            if res.returncode == 0:
                ok = True
                break
            detail = (res.stdout or "") + (res.stderr or "")
        if ok:
            applied += 1
            log(f" + {patch.name}")
        else:
            errors.append(f"{patch.name}: {detail.strip().splitlines()[:3]}")
    return applied, errors


def _wrap(text: str, width: int) -> list[str]:
    """Greedy word wrap used for the deviation report."""
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        if not cur:
            cur = w
        elif len(cur) + 1 + len(w) <= width:
            cur = f"{cur} {w}"
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


# ---------------------------------------------------------------------------
# Manifest construction (pure, no I/O)
# ---------------------------------------------------------------------------

def build_manifest(dxc_root: Path) -> tuple[list[tuple[Path, str]], list[str]]:
    """Return ([(absolute_source, vendor-relative-destination)], [errors])."""
    entries: list[tuple[Path, str]] = []
    errors: list[str] = []
    seen_dest: dict[str, Path] = {}

    def add(src_rel: str, dst_rel: str, required: bool = True) -> None:
        src = dxc_root / src_rel
        if not src.is_file():
            if required:
                errors.append(f"MISSING  {src_rel}")
            return
        if dst_rel in seen_dest:
            errors.append(
                f"DUPLICATE {dst_rel}  ({src_rel} vs {seen_dest[dst_rel]})")
            return
        seen_dest[dst_rel] = src
        entries.append((src, dst_rel))

    # ---- include/dxc ------------------------------------------------------
    for tree in INCLUDE_DXC_TREES:
        base = dxc_root / "include" / "dxc" / tree
        if not base.is_dir():
            errors.append(f"MISSING DIR  include/dxc/{tree}")
            continue
        for f in walk_files(base):
            rel = f.relative_to(base).as_posix()
            add(f"include/dxc/{tree}/{rel}", f"vendor/include/dxc/{tree}/{rel}")
    for name in INCLUDE_DXC_FILES:
        add(f"include/dxc/{name}", f"vendor/include/dxc/{name}")

    # ---- include/llvm -----------------------------------------------------
    for tree in INCLUDE_LLVM_TREES:
        base = dxc_root / "include" / tree
        if not base.is_dir():
            errors.append(f"MISSING DIR  include/{tree}")
            continue
        # exclusions are relative to the tree root, not to include/
        for f in walk_files(base,
                            exclude_trees=tuple(t[len(tree) + 1:]
                                                for t in INCLUDE_LLVM_EXCLUDE_TREES
                                                if t.startswith(tree + "/")),
                            exclude_files=tuple(x[len(tree) + 1:]
                                                for x in INCLUDE_LLVM_EXCLUDE_FILES
                                                if x.startswith(tree + "/"))):
            rel = f.relative_to(base).as_posix()
            add(f"include/{tree}/{rel}", f"vendor/include/{tree}/{rel}")
    for name in INCLUDE_LLVM_FILES:
        add(f"include/{name}", f"vendor/include/{name}")

    # ---- include/llvm-c ---------------------------------------------------
    for name in INCLUDE_LLVM_C_FILES:
        add(f"include/{name}", f"vendor/include/{name}")
    for tree in INCLUDE_LLVM_C_TREES:
        base = dxc_root / "include" / tree
        if not base.is_dir():
            errors.append(f"MISSING DIR  include/{tree}")
            continue
        for f in walk_files(base):
            rel = f.relative_to(base).as_posix()
            add(f"include/{tree}/{rel}", f"vendor/include/{tree}/{rel}")

    # ---- compile-closure headers (verified necessary, not in 02 §3) ------
    for name in COMPILE_CLOSURE_LLVM_HEADERS:
        add(f"include/{name}", f"vendor/include/{name}")

    # ---- lib/ compiled sources -------------------------------------------
    for subsystem, rels in SUBSYSTEM_SOURCES.items():
        for rel in rels:
            if not rel.lower().endswith((".cpp", ".c")):
                errors.append(f"BAD MANIFEST ENTRY ({subsystem}): {rel} is not a .c/.cpp file")
                continue
            if rel.lower().endswith(".inc.cpp"):
                errors.append(f"BAD MANIFEST ENTRY ({subsystem}): {rel} is header-only")
                continue
            add(f"lib/{rel}", f"vendor/lib/{rel}")

    # ---- lib/ private headers (*.h, *.inc, *.def, *.td, Unix/, Windows/) --
    private_dirs = sorted({Path(rel).parent.as_posix()
                           for rels in SUBSYSTEM_SOURCES.values()
                           for rel in rels})
    for rel_dir in private_dirs:
        base = dxc_root / "lib" / rel_dir
        if not base.is_dir():
            errors.append(f"MISSING DIR  lib/{rel_dir}")
            continue
        for f in walk_files(base):
            if not is_private_header(f.name):
                if f.suffix.lower() not in (".cpp", ".c"):
                    errors.append(f"UNEXPECTED FILE  lib/{rel_dir}/{f.name}")
                continue
            rel = f.relative_to(base).as_posix()
            add(f"lib/{rel_dir}/{rel}", f"vendor/lib/{rel_dir}/{rel}")

    return entries, errors


# ---------------------------------------------------------------------------
# Source list emission
# ---------------------------------------------------------------------------

CMAKE_HEADER = """\
# AUTO-GENERATED by scripts/sync_from_dxc.py - DO NOT EDIT BY HAND.
#
# Canonical list of vendored DXC/LLVM 3.7 translation units for
# luisa-compute-ext-dxil-builder-core. Regenerate with:
#
#   python scripts/sync_from_dxc.py --dxc-root <DXC checkout>
#
# Pinned upstream commit: {commit}
# Manifest fingerprint:   {fingerprint}
# Files:                  {n_files}
"""

LUA_HEADER = """\
-- AUTO-GENERATED by scripts/sync_from_dxc.py - DO NOT EDIT BY HAND.
--
-- Canonical list of vendored DXC/LLVM 3.7 translation units for
-- lc-dxil-builder-core. Must stay byte-identical to sources.cmake.
-- Regenerate with:
--
--   python scripts/sync_from_dxc.py --dxc-root <DXC checkout>
--
-- Pinned upstream commit: {commit}
-- Manifest fingerprint:   {fingerprint}
-- Files:                  {n_files}
"""

# Private include directories required by the vendored TUs, in resolution order.
#   config/                        hand-audited portable llvm/Config/*.h,
#                                  llvm/Support/DataTypes.h and dxc/config.h
#                                  MUSThave precedence over vendor/include.
#   generated/                     DxilValidation.inc / DxilValidationImpl.inc /
#                                  DxcDisassembler.inc
#   vendor/include/                the DXC + LLVM 3.7 header subset
#   vendor/include/llvm/llvm_assert  required because lib/Support/assert.cpp does
#                                  #include "assert.h" and expects llvm_assert/
#                                  assert.h (upstream: DXC CMakeLists.txt:622
#                                  include_directories(BEFORE .../llvm/llvm_assert))
#   vendor/lib/Support/            LLVM 3.7 private Support headers
CORE_PRIVATE_INCLUDE_DIRS = [
    "config",
    "generated",
    "vendor/include",
    "vendor/include/llvm/llvm_assert",
    "vendor/lib/Support",
]



def sorted_source_paths() -> dict[str, list[str]]:
    """Emission group -> ["vendor/lib/<rel>", ...] with forward slashes.

    Groups, and their order, follow EMIT_GROUPS: 14 groups == the 14 link
    libraries of 02 §1 and the 14 ${DXIL_BUILDER_*_SOURCES} CMake variables.
    Paths inside a group are sorted so the generated files are byte-stable.
    """
    raw = {subsystem: [f"vendor/lib/{rel}" for rel in rels]
           for subsystem, rels in SUBSYSTEM_SOURCES.items()}
    out: dict[str, list[str]] = {}
    for group, members in EMIT_GROUPS:
        merged: list[str] = []
        for member in members:
            merged.extend(raw[member])
        out[group] = sorted(merged)
    return out


def all_source_paths(grouped: dict[str, list[str]]) -> list[str]:
    merged: list[str] = []
    for paths in grouped.values():
        merged.extend(paths)
    return sorted(set(merged))


def write_sources_cmake(grouped: dict[str, list[str]], fingerprint: str) -> None:
    all_paths = all_source_paths(grouped)
    lines = [CMAKE_HEADER.format(commit=PINNED_COMMIT,
                                 fingerprint=fingerprint,
                                 n_files=len(all_paths))]
    # Leaf lists ------------------------------------------------
    for subsystem in grouped:
        var = f"DXIL_BUILDER_{subsystem.upper()}_SOURCES"
        lines.append(f"set({var}")
        for p in grouped[subsystem]:
            lines.append(f"        {p}")
        lines.append(")\n")
    # Aggregated list -------------------------------------------
    lines.append("set(DXIL_BUILDER_CORE_SOURCES")
    for subsystem in grouped:
        var = f"DXIL_BUILDER_{subsystem.upper()}_SOURCES"
        lines.append(f"        ${{{var}}}")
    lines.append(")\n")
    # Include dirs ----------------------------------------------
    lines.append("set(DXIL_BUILDER_CORE_PRIVATE_INCLUDE_DIRS")
    for inc in CORE_PRIVATE_INCLUDE_DIRS:
        lines.append(f"        {inc}")
    lines.append(")\n")
    SOURCES_CMAKE.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def write_sources_lua(grouped: dict[str, list[str]], fingerprint: str) -> None:
    all_paths = all_source_paths(grouped)
    lines = [LUA_HEADER.format(commit=PINNED_COMMIT,
                               fingerprint=fingerprint,
                               n_files=len(all_paths))]
    # NOTE: xmake's import() only re-exports *functions* from a module, so the
    # tables stay local and are handed out through accessors (see xmake.lua).
    lines.append("local groups = {")
    for subsystem in grouped:
        lines.append(f"    {subsystem} = {{")
        for p in grouped[subsystem]:
            lines.append(f'        "{p}",')
        lines.append("    },")
    lines.append("}")
    lines.append("")
    lines.append("    -- Flat, de-duplicated union of every group above.")
    lines.append("local all = {")
    for p in all_paths:
        lines.append(f'    "{p}",')
    lines.append("}")
    lines.append("")
    lines.append("-- Private include dirs, in resolution order (see sources.cmake).")
    lines.append("local includedirs = {")
    for inc in CORE_PRIVATE_INCLUDE_DIRS:
        lines.append(f'    "{inc}",')
    lines.append("}")
    lines.append("")
    lines.append("-- xmake's import() re-exports the module's global *functions* only, so")
    lines.append("-- these accessors are the public interface (see xmake.lua).")
    lines.append("function get_groups() return groups end")
    lines.append("")
    lines.append("function get_all() return all end")
    lines.append("")
    lines.append("function get_includedirs() return includedirs end")
    SOURCES_LUA.write_text("\n".join(lines), encoding="utf-8", newline="\n")


# ---------------------------------------------------------------------------
# Main driver
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract the pinned DXC / LLVM 3.7 subset into "
                    "src/ext/dxil_builder/vendor/ and regenerate the build "
                    "system source lists.",
    )
    parser.add_argument("--dxc-root", required=True, type=Path,
                        help="path to the DirectXShaderCompiler checkout "
                             "(e.g. D:/DirectXShaderCompiler)")
    parser.add_argument("--skip-commit-check", action="store_true",
                        help="do not verify that the checkout is at the pinned "
                             f"commit ({PINNED_COMMIT})")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="print every copied file")
    parser.add_argument("--apply-patches", action="store_true",
                        help="after syncing, apply every patches/*.patch to "
                             "vendor/ (default: leave vendor/ pristine upstream)")
    args = parser.parse_args(argv)

    dxc_root: Path = args.dxc_root.expanduser().resolve()
    if not dxc_root.is_dir():
        log(f"error: --dxc-root is not a directory: {dxc_root}")
        return 2
    if not (dxc_root / "include" / "dxc").is_dir() or not (dxc_root / "lib").is_dir():
        log(f"error: {dxc_root} does not look like a DirectXShaderCompiler "
            f"checkout (missing include/dxc or lib)")
        return 2

    log(f"DXC root:     {dxc_root}")
    log(f"Project dir:  {PROJECT_DIR}")
    log("")

    # ---- 0. pinned commit -------------------------------------------------
    if args.skip_commit_check:
        log("[0/6] commit check skipped (--skip-commit-check)")
    else:
        head = run_git_head(dxc_root)
        if head is None:
            log("[0/6] WARNING: could not read the git HEAD of the DXC checkout "
                "(not a git repo, or git not installed).\n"
                f"      Expected pinned commit {PINNED_COMMIT}.\n"
                "      Re-run with --skip-commit-check to acknowledge.")
            return 2
        if head != PINNED_COMMIT:
            log(f"[0/6] ERROR: DXC checkout is at {head},\n"
                f"      but dxil_builder is pinned to {PINNED_COMMIT}\n"
                f"      ({PINNED_COMMIT_NOTE}).\n"
                "      Use --skip-commit-check to override deliberately.")
            return 2
        log(f"[0/6] commit OK ({PINNED_COMMIT})")

    # ---- 1. build + validate the manifest --------------------------------
    entries, errors = build_manifest(dxc_root)
    if errors:
        log(f"[1/6] MANIFEST VERIFICATION FAILED ({len(errors)} problem(s)):")
        for err in errors:
            log(f"      {err}")
        return 1
    log(f"[1/6] manifest verified: {len(entries)} files exist in the DXC tree")

    # ---- 2. wipe + repopulate vendor/ ------------------------------------
    if VENDOR_DIR.exists():
        shutil.rmtree(VENDOR_DIR)
    VENDOR_DIR.mkdir(parents=True, exist_ok=True)

    copied: list[Path] = []
    for src, dst_rel in entries:
        dst = PROJECT_DIR / dst_rel
        copy_file(src, dst, copied)
        if args.verbose:
            log(f"      + {dst_rel}")

    vendor_files = [p for p in VENDOR_DIR.rglob("*") if p.is_file()]
    compiled_tus = [p for p in vendor_files
                    if p.suffix.lower() in (".cpp", ".c")
                    and not p.name.lower().endswith(".inc.cpp")]
    log(f"[2/6] vendor/ repopulated: {len(vendor_files)} files "
        f"({len(compiled_tus)} TUs + included .inc.cpp headers)")

    # guard: pruned files must not be present
    violations = [rel for rel in FORBIDDEN_VENDOR_FILES
                  if (PROJECT_DIR / rel).exists()]
    if violations:
        log("[2/6] ERROR: pruned files leaked into vendor/:")
        for rel in violations:
            log(f"      {rel}")
        return 1
    if not (PROJECT_DIR / HEADER_ONLY_INC_CPP).is_file():
        log(f"[2/6] ERROR: expected header-only source is missing: "
            f"{HEADER_ONLY_INC_CPP}")
        return 1
    compiled = {f"vendor/lib/{rel}" for rels in SUBSYSTEM_SOURCES.values()
                for rel in rels}
    if HEADER_ONLY_INC_CPP in compiled:
        log(f"[2/6] ERROR: {HEADER_ONLY_INC_CPP} must not be compiled directly")
        return 1

    # ---- 3. Intrinsics.gen ------------------------------------------------
    intrinsics_src = next(
        (dxc_root / rel for rel in INTRINSICS_GEN_CANDIDATES
         if (dxc_root / rel).is_file()), None)
    intrinsics_dst = CONFIG_DIR / "llvm" / "IR" / "Intrinsics.gen"
    if intrinsics_src is not None:
        intrinsics_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(intrinsics_src, intrinsics_dst)
        log(f"[3/6] config/llvm/IR/Intrinsics.gen <- "
            f"{intrinsics_src.relative_to(dxc_root).as_posix()} "
            f"({intrinsics_dst.stat().st_size} bytes)")
    elif intrinsics_dst.is_file():
        log(f"[3/6] WARNING: no Intrinsics.gen in the DXC build tree; keeping the "
            f"committed copy ({intrinsics_dst.stat().st_size} bytes)")
    else:
        log("[3/6] ERROR: Intrinsics.gen not found in the DXC build tree and no "
            "committed copy exists.\n"
            f"      Looked for: {', '.join(INTRINSICS_GEN_CANDIDATES)}")
        return 1

    # ---- 4. generated *.inc ----------------------------------------------
    hctgen = dxc_root / "utils" / "hct" / "hctgen.py"
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    for mode, build_rel, dst_rel in GENERATED_ARTIFACTS:
        dst = PROJECT_DIR / dst_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        generated = False
        if hctgen.is_file():
            cmd = [sys.executable, str(hctgen), mode,
                   "--output", str(dst), "--force-lf"]
            try:
                res = subprocess.run(cmd, cwd=str(hctgen.parent),
                                     capture_output=True, text=True,
                                     check=False)
            except OSError as exc:                      # pragma: no cover
                log(f"      hctgen.py {mode}: {exc}")
                res = None
            if res is not None and res.returncode == 0 and dst.is_file():
                generated = True
                log(f"[4/6] {dst_rel} <- hctgen.py {mode} "
                    f"({dst.stat().st_size} bytes)")
            else:
                detail = (res.stderr or res.stdout).strip() if res else "no output"
                log(f"      hctgen.py {mode} failed ({detail.splitlines()[-1] if detail else '?'});"
                    f" falling back to the DXC build tree")
        if not generated:
            fallback = dxc_root / build_rel
            if not fallback.is_file():
                log(f"[4/6] ERROR: cannot generate {dst_rel} and the fallback "
                    f"{build_rel} is missing")
                return 1
            shutil.copy2(fallback, dst)
            with dst.open("rb") as f:
                data = f.read().replace(b"\r\n", b"\n")
            dst.write_bytes(data)
            log(f"[4/6] {dst_rel} <- {build_rel} (fallback copy, "
                f"{dst.stat().st_size} bytes)")

    # ---- 5. optional Config/*.def mirror ---------------------------------
    def_copied = 0
    for rel in CONFIG_DEF_CANDIDATES:
        src = dxc_root / rel
        if src.is_file():
            dst = VENDOR_DIR / "include" / "llvm" / "Config" / src.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            def_copied += 1
    log(f"[5/6] llvm/Config/*.def dispatch tables mirrored: {def_copied}")

    # refresh the vendor inventory now that the .def tables are in place
    vendor_files = [p for p in VENDOR_DIR.rglob("*") if p.is_file()]

    # ---- 6. source lists + fingerprint -----------------------------------
    grouped = sorted_source_paths()
    all_paths = all_source_paths(grouped)

    # every listed source must actually exist after the copy
    absent = [p for p in all_paths if not (PROJECT_DIR / p).is_file()]
    if absent:
        log("[6/6] ERROR: listed sources missing after copy:")
        for p in absent:
            log(f"      {p}")
        return 1

    digest = hashlib.sha256()
    for rel in all_paths:
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256_file(PROJECT_DIR / rel)))
    fingerprint = digest.hexdigest()
    write_sources_cmake(grouped, fingerprint)
    write_sources_lua(grouped, fingerprint)

    # ---- summary ---------------------------------------------------------
    total_loc = 0
    tu_loc = 0
    for p in vendor_files:
        n = count_lines(p)
        total_loc += n
        if p.suffix.lower() in (".cpp", ".c") and not p.name.lower().endswith(".inc.cpp"):
            tu_loc += n
    generated_files = [PROJECT_DIR / d for _, _, d in GENERATED_ARTIFACTS]
    gen_loc = sum(count_lines(p) for p in generated_files if p.is_file())

    log("")
    log("=" * 78)
    log("SUMMARY")
    log("=" * 78)
    log(f"  pinned commit            : {PINNED_COMMIT}")
    for subsystem in grouped:
        log(f"  sources/{subsystem:<22}: {len(grouped[subsystem]):>4} TUs")
    log(f"  sources total            : {len(all_paths):>4} TUs")
    log(f"  vendor/ files            : {len(vendor_files):>4} files")
    log(f"  vendor/ LOC (all)        : {total_loc:>7}")
    log(f"  vendor/ LOC (.c/.cpp)    : {tu_loc:>7}")
    log(f"  generated/*.inc + *.gen  : {gen_loc:>7} lines")
    log(f"  manifest SHA-256         : {fingerprint}")
    log("=" * 78)
    if PRUNED_DEVIATIONS:
        log("  DEVIATIONS from plans/02 §3 KEEP list:")
        for rel, reason in PRUNED_DEVIATIONS.items():
            log(f"    - vendor/lib/{rel}")
            for chunk in _wrap(reason, 70):
                log(f"        {chunk}")
        log("=" * 78)
    if KEPT_ADDITIONS:
        log("  ADDITIONS to the plans/02 §3 PRUNE list:")
        for rel, reason in KEPT_ADDITIONS.items():
            log(f"    + vendor/lib/{rel}")
            for chunk in _wrap(reason, 70):
                log(f"        {chunk}")
        log("=" * 78)
    log("  NOTE: sources.cmake / sources.lua were regenerated (identical lists).")
    if args.apply_patches:
        log("")
        log("[7/7] applying patches/")
        applied, patch_errors = apply_patches(PATCH_DIR)
        if patch_errors:
            log(f"[7/7] ERROR: {len(patch_errors)} patch(es) failed:")
            for err in patch_errors:
                log(f"      {err}")
            return 1
        log(f"[7/7] {applied} patch(es) applied cleanly")
    else:
        log("  NOTE: vendor/ is pristine upstream - patches/ is applied separately")
        log("        (re-run with --apply-patches to apply them in one step).")
    return 0


if __name__ == "__main__":
    sys.exit(main())