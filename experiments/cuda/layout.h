#pragma once

// Float4 with premultiplied colors and alpha last. Pitches are in pixels.
struct Frame {
    int sw, sh, srcPitch, dw, dh, dstPitch;
};

// Q28.36 includes the pixel-center adjustment in tx/ty. Keep integer precision
// until after extracting the texel, so large translations don't erase subpixels.
constexpr int fracBits = 36;
constexpr long long unit = 1LL << fracBits;

struct Sample {
    long long xx, yx, tx, xy, yy, ty;
    int source;
};

constexpr int tileSize = 16;
