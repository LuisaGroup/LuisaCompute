///////////////////////////////////////////////////////////////////////////////
//
//  dxil_builder: portable replacement for the DXC build-generated
//  <dxc/Support/SharedLibAffix.h> (upstream template:
//  lib/DxcSupport/SharedLibAffix.inc).
//
//  Upstream DXC only ever builds/runs this on Windows, where the CMake
//  configure step resolves CMAKE_SHARED_LIBRARY_PREFIX to "" and
//  CMAKE_SHARED_LIBRARY_SUFFIX to ".dll". dxil_builder must also build on
//  Linux, where a shared library is "libNAME.so", so both halves of the affix
//  are selected with a plain compile-time platform test.
//
///////////////////////////////////////////////////////////////////////////////

#pragma once

#ifdef _WIN32

#define CMAKE_SHARED_LIBRARY_PREFIX ""
#define CMAKE_SHARED_LIBRARY_SUFFIX ".dll"

#else /* !_WIN32 */

#define CMAKE_SHARED_LIBRARY_PREFIX "lib"
#define CMAKE_SHARED_LIBRARY_SUFFIX ".so"

#endif /* _WIN32 */

/* Defensive fallbacks, mirroring the upstream generated header: keep the macros
   usable even if some embedder pre-defines them to an empty value. */
#ifndef CMAKE_SHARED_LIBRARY_PREFIX
#define CMAKE_SHARED_LIBRARY_PREFIX
#endif

#ifndef CMAKE_SHARED_LIBRARY_SUFFIX
#define CMAKE_SHARED_LIBRARY_SUFFIX
#endif