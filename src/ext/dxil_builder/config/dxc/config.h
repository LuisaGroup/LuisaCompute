///////////////////////////////////////////////////////////////////////////////
//
//  dxil_builder: hand-audited, portable replacement for the cmake-generated
//  <dxc/config.h> (upstream template: include/dxc/config.h.cmake).
//
//  Deliberate differences from the upstream generated header:
//    * DXC_DISABLE_ALLOCATOR_OVERRIDES is ALWAYS defined. Upstream
//      lib/DxcSupport/dxcmem.cpp overrides global operator new / operator
//      delete unless this macro is set; LuisaCompute already owns a global
//      allocator (lc-core), so the override must never be compiled in.
//    * DXC_CODEGEN_EXCEPTIONS_TRAP is never defined: we convert hlsl::Exception
//      at the DXC integration boundary instead of trapping.
//
//  Consumers: vendor include/dxc/Support/WinIncludes.h does
//  `#include "dxc/config.h"`, so this file must be reachable as <dxc/config.h>
//  (i.e. the config/ directory is on the internal include path and precedes
//  vendor/include/).
//
///////////////////////////////////////////////////////////////////////////////

#ifndef DXIL_BUILDER_DXC_CONFIG_H
#define DXIL_BUILDER_DXC_CONFIG_H

/* Disable overriding memory allocators. */
#define DXC_DISABLE_ALLOCATOR_OVERRIDES 1

/* Generate a trap if an hlsl::Exception is thrown during code generation
   (intentionally NOT defined - see file header). */
/* #undef DXC_CODEGEN_EXCEPTIONS_TRAP */

#endif /* DXIL_BUILDER_DXC_CONFIG_H */