#pragma once

#include <cstdint>

namespace cuda::rasterization {

constexpr unsigned int SUBPIXEL = 256;
constexpr unsigned int TRIANGLE_ID_BITS = 24;
constexpr unsigned int TRIANGLE_ID_LIMIT = 1u << TRIANGLE_ID_BITS;
constexpr unsigned int TRIANGLE_ID_MASK = TRIANGLE_ID_LIMIT - 1u;
constexpr unsigned int MIN_WARP_MASK_REFERENCES = 512;

struct ScreenVertex {
    int x, y; // fixed-point screen coordinates, Y points down
    float z; // post-divide depth, affine in screen space
};

struct ScreenTriangle {
    ScreenVertex a;
    ScreenVertex b;
    ScreenVertex c;

    float dzdx;
    float dzdy;

    uint32_t color;

    int min_x;
    int min_y;
    int max_x;
    int max_y;
};

}
