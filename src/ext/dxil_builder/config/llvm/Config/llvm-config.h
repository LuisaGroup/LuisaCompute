/*===------- llvm/Config/llvm-config.h - llvm configuration -------*- C -*-===*/
/*                                                                            */
/*                     The LLVM Compiler Infrastructure                       */
/*                                                                            */
/* This file is distributed under the University of Illinois Open Source      */
/* License. See LICENSE.TXT for details.                                      */
/*                                                                            */
/*===----------------------------------------------------------------------===*/

/* dxil_builder: hand-audited, portable replacement for the cmake-generated
 * <llvm/Config/llvm-config.h>. Values mirror the two reference DXC build trees
 *   D:/DirectXShaderCompiler/build/Release/include/llvm/Config/llvm-config.h   (Windows)
 *   D:/DirectXShaderCompiler/build-wsl/include/llvm/Config/llvm-config.h       (Linux)
 * with the platform-dependent half selected by _WIN32 so that a single
 * committed header serves both targets (no CMake configure step, no
 * config-ix.cmake probing, no host-tool bootstrap).
 *
 * The LLVM 3.7 DXIL spec is frozen: version numbers, default target triple and
 * feature switches are constant. */

/* This file enumerates variables from the LLVM configuration so that they
   can be in exported headers and won't override package specific directives.
   This is a C header that can be included in the llvm-c headers. */

#ifndef LLVM_CONFIG_H
#define LLVM_CONFIG_H

/* Installation directory for binary executables */
/* #undef LLVM_BINDIR */

/* Time at which LLVM was configured */
/* #undef LLVM_CONFIGTIME */

/* Installation directory for data files */
/* #undef LLVM_DATADIR */

/* Target triple LLVM will generate code for by default
 * (frozen: DXIL is the only target dxil_builder ever emits). */
#define LLVM_DEFAULT_TARGET_TRIPLE "dxil-ms-dx"

/* Installation directory for documentation */
/* #undef LLVM_DOCSDIR */

/* Define if threads enabled */
#define LLVM_ENABLE_THREADS 1

/* Installation directory for config files */
/* #undef LLVM_ETCDIR */

/* Has gcc/MSVC atomic intrinsics */
#define LLVM_HAS_ATOMICS 1

#ifdef _WIN32

/* Host triple LLVM will be executed on */
#define LLVM_HOST_TRIPLE "x86_64-pc-win32"

/* Installation prefix directory */
#define LLVM_PREFIX "C:/Program Files/LLVM"

/* Define if this is Win32ish platform */
#define LLVM_ON_WIN32 1

/* Define if this is Unixish platform */
/* #undef LLVM_ON_UNIX */

#else /* !_WIN32 */

/* Host triple LLVM will be executed on */
#define LLVM_HOST_TRIPLE "x86_64-unknown-linux-gnu"

/* Installation prefix directory */
#define LLVM_PREFIX "/usr/local"

/* Define if this is Unixish platform */
#define LLVM_ON_UNIX 1

/* Define if this is Win32ish platform */
/* #undef LLVM_ON_WIN32 */

#endif /* _WIN32 */

/* Installation directory for include files */
/* #undef LLVM_INCLUDEDIR */

/* Installation directory for .info files */
/* #undef LLVM_INFODIR */

/* Installation directory for man pages */
/* #undef LLVM_MANDIR */

/* LLVM architecture name for the native architecture, if available */
#define LLVM_NATIVE_ARCH X86

/* LLVM name for the native AsmParser init function, if available */
/* #undef LLVM_NATIVE_ASMPARSER */

/* LLVM name for the native AsmPrinter init function, if available */
/* #undef LLVM_NATIVE_ASMPRINTER */

/* LLVM name for the native Disassembler init function, if available */
/* #undef LLVM_NATIVE_DISASSEMBLER */

/* LLVM name for the native Target init function, if available */
/* #undef LLVM_NATIVE_TARGET */

/* LLVM name for the native TargetInfo init function, if available */
/* #undef LLVM_NATIVE_TARGETINFO */

/* LLVM name for the native target MC init function, if available */
/* #undef LLVM_NATIVE_TARGETMC */

/* Define if we have the Intel JIT API runtime support library */
/* #undef LLVM_USE_INTEL_JITEVENTS */

/* Define if we have the oprofile JIT-support library */
/* #undef LLVM_USE_OPROFILE */

/* Major version of the LLVM API */
#define LLVM_VERSION_MAJOR 3

/* Minor version of the LLVM API */
#define LLVM_VERSION_MINOR 7

/* Patch version of the LLVM API */
#define LLVM_VERSION_PATCH 0

/* LLVM version string (dxil_builder tag instead of the DXC build stamp, so the
 * committed header is byte-stable across machines and does not leak build ids
 * into shipped binaries). */
#define LLVM_VERSION_STRING "3.7.0-dxil-builder"

/* Define if we link Polly to the tools */
/* #undef LINK_POLLY_INTO_TOOLS */

#endif /* LLVM_CONFIG_H */