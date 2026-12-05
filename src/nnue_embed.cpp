
#undef INCBIN_STYLE
#define INCBIN_STYLE INCBIN_STYLE_SNAKE

#undef INCBIN_PREFIX
#define INCBIN_PREFIX g_

#include "incbin.h"

#ifndef EVALFILE
#error "EVALFILE must be defined by CMake"
#endif

INCBIN(nnue, EVALFILE);