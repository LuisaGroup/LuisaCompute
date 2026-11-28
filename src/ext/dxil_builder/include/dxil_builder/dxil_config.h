#pragma once

#include <luisa/core/dll_export.h>

// Public export macro for the LuisaCompute DXIL builder extension library.
// Follows <luisa/core/dll_export.h>; define LUISA_DXIL_BUILDER_STATIC_LIB when
// linking the builder statically, or LUISA_DXIL_BUILDER_EXPORT_DLL when
// compiling the builder itself as a shared library.
#ifdef LUISA_DXIL_BUILDER_STATIC_LIB
#define LUISA_DXIL_BUILDER_API
#else
#ifdef LUISA_DXIL_BUILDER_EXPORT_DLL
#define LUISA_DXIL_BUILDER_API LUISA_DECLSPEC_DLL_EXPORT
#else
#define LUISA_DXIL_BUILDER_API LUISA_DECLSPEC_DLL_IMPORT
#endif
#endif

// Semantic version of the public luisa::dxil API surface.
#define LUISA_DXIL_BUILDER_VERSION_MAJOR 1
#define LUISA_DXIL_BUILDER_VERSION_MINOR 0
#define LUISA_DXIL_BUILDER_VERSION_PATCH 0
