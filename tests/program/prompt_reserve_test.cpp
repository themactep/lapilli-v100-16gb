// tests/program/prompt_reserve_test.cpp - a serving run's reserve never falls below the measured prompt floor,
// while a larger one is kept.
#include "basalt/program/options.hpp"

#include <cstdio>

using namespace basalt::program;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

int main() {
    CHECK(kPromptVramReserveMib >= 384);            // the measured prompt floor
    CHECK(prompt_vram_reserve_mib(256) == kPromptVramReserveMib);
    CHECK(prompt_vram_reserve_mib(0) == kPromptVramReserveMib);
    CHECK(prompt_vram_reserve_mib(kPromptVramReserveMib) == kPromptVramReserveMib);
    CHECK(prompt_vram_reserve_mib(700) == 700);     // the default and anything above it is kept
    if (g_fail) { std::printf("prompt_reserve_test: %d failures\n", g_fail); return 1; }
    std::printf("prompt_reserve_test: ok\n");
    return 0;
}
