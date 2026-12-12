#pragma once

namespace ktcuda {
// Passed by value as kernel arguments. No staging frames or per-launch
// allocation on the device. Pitches are measured in BGRA float4 pixels.
constexpr int tile = 16;
constexpr int maxDraws = 32;
constexpr int fraction = 36;
constexpr long long unit = 1LL << fraction;

struct Image {
    unsigned long long address;
    int width, height, pitch, x, y;
};

struct Op {
    Image src;
    long long xx, yx, tx, xy, yy, ty; // inverse, Q28.36, in layer coordinates
    int left, top, right, bottom, repeats;
    float opacity;
};

// Private kernel ABI, independent of the AE SDK constants and popup numbering.
enum class Blend : int {
    Unsupported, Front, Behind, Add, Multiply, Screen, Overlay, HardLight,
    Darken, Lighten, Exclusion, Subtract
};

struct Batch {
    Image dst;
    int count, first, startX, startY;
    Blend mode;
    int dense;
    Op ops[maxDraws];
};
static_assert(sizeof(Image) == 32 && sizeof(Op) == 104 && sizeof(Batch) <= 4096,
              "Unexpected host/device parameter layout");
}
