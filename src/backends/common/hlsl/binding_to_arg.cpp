// `binding_to_arg` now lives in `common/shader_abi` (see
// ../shader_abi/binding_to_arg.cpp); this translation unit only keeps the file
// list of both build systems stable, and deliberately defines nothing so the
// single definition is never duplicated.
#include "binding_to_arg.h"