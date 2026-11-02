// Shared by the C++ sources of the Kac viewer's compiled core (kac_core).
#pragma once
#if defined(_WIN32)
#define KAC_API extern "C" __declspec(dllexport)
#elif defined(__EMSCRIPTEN__)
#include <emscripten/emscripten.h>
#define KAC_API extern "C" EMSCRIPTEN_KEEPALIVE
#else
#define KAC_API extern "C" __attribute__((visibility("default")))
#endif
