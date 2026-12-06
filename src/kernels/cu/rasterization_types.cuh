#pragma once

#include <cstdint>

namespace cuda::rasterization {

constexpr int SUBPIXEL = 256;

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
