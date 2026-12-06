#include "../defines.h"
#include "rasterization_helpers.cuh"
#include "rasterization_types.cuh"
#include <cuda_runtime.h>
#include <libgpu/cuda/utils.h>

#include "rasterization_kernels.cuh"

namespace {

using cuda::rasterization::clamp01;
using cuda::rasterization::ScreenTriangle;
using cuda::rasterization::ScreenVertex;
using cuda::rasterization::SUBPIXEL;

__device__ bool insideEdge(
    const ScreenVertex& a,
    const ScreenVertex& b,
    const int px,
    const int py)
{
    const int64_t value = int64_t(b.x - a.x) * (py - a.y)
        - int64_t(b.y - a.y) * (px - a.x);

    const bool top_left = b.y < a.y || (b.y == a.y && b.x > a.x);

    return value > 0 || (value == 0 && top_left);
}

__global__ void rasterize_tiles(
    const ScreenTriangle* const triangles,
    const unsigned int* const tile_offsets,
    const unsigned int* const tile_triangle_ids,
    uint64_t* const framebuffer,
    const int width,
    const int height)
{
    const int x = blockIdx.x * TILE_SIZE + threadIdx.x;
    const int y = blockIdx.y * TILE_SIZE + threadIdx.y;

    if (x >= width || y >= height)
        return;

    const unsigned int tile_id = blockIdx.y * gridDim.x + blockIdx.x;

    const int px = x * SUBPIXEL + SUBPIXEL / 2;
    const int py = y * SUBPIXEL + SUBPIXEL / 2;

    const unsigned int begin = tile_offsets[tile_id];
    const unsigned int end = tile_offsets[tile_id + 1];

    uint64_t best = ~uint64_t { 0 };

    for (unsigned int j = begin; j < end; ++j) {
        const unsigned int triangle_id = tile_triangle_ids[j];
        const ScreenTriangle& triangle = triangles[triangle_id];

        if (!insideEdge(triangle.a, triangle.b, px, py)
            || !insideEdge(triangle.b, triangle.c, px, py)
            || !insideEdge(triangle.c, triangle.a, px, py))
            continue;

        const float row_depth = fmaf(
            triangle.dzdy, float(py - triangle.a.y), triangle.a.z);

        const float depth = clamp01(fmaf(
            triangle.dzdx, float(px - triangle.a.x), row_depth));

        const uint64_t fragment = (uint64_t(__float_as_uint(depth)) << 32) | triangle.color;

        if (fragment < best)
            best = fragment;
    }

    framebuffer[size_t(y) * width + x] = best;
}

}

namespace cuda::rasterization {

void launch_rasterize_tiles(
    const gpu::WorkSize& work_size,
    const ScreenTriangle* const triangles,
    const unsigned int* const tile_offsets,
    const unsigned int* const tile_triangle_ids,
    uint64_t* const framebuffer,
    const int width,
    const int height,
    const cudaStream_t stream)
{
    ::rasterize_tiles<<<
        work_size.cuGridSize(), work_size.cuBlockSize(), 0, stream>>>(
        triangles, tile_offsets, tile_triangle_ids,
        framebuffer, width, height);

    CUDA_CHECK_KERNEL(stream);
}

}