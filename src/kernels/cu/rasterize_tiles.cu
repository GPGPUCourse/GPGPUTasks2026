#include "../defines.h"
#include "rasterization_helpers.cuh"
#include "rasterization_types.cuh"
#include <cuda_runtime.h>
#include <libgpu/cuda/utils.h>

#include "rasterization_kernels.cuh"

namespace {

using cuda::rasterization::fragmentAt;
using cuda::rasterization::ScreenTriangle;
using cuda::rasterization::SUBPIXEL;

__global__ void rasterize_tiles(
    const ScreenTriangle* const __restrict__ triangles,
    const unsigned int* const __restrict__ tile_offsets,
    const unsigned int* const __restrict__ tile_triangle_ids,
    uint64_t* const __restrict__ framebuffer,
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

    if (begin == end)
        return;

    const size_t pixel = size_t(y) * width + x;
    uint64_t best = framebuffer[pixel];

    for (unsigned int j = begin; j < end; ++j) {
        const unsigned int triangle_id = tile_triangle_ids[j];
        const ScreenTriangle& triangle = triangles[triangle_id];

        if (px < triangle.min_x || px > triangle.max_x
            || py < triangle.min_y || py > triangle.max_y)
            continue;

        const uint64_t fragment = fragmentAt(triangle, px, py);
        if (fragment < best)
            best = fragment;
    }

    framebuffer[pixel] = best;
}

}

namespace cuda::rasterization {

void launch_rasterize_tiles(
    const gpu::WorkSize& work_size,
    const ScreenTriangle* const __restrict__ triangles,
    const unsigned int* const __restrict__ tile_offsets,
    const unsigned int* const __restrict__ tile_triangle_ids,
    uint64_t* const __restrict__ framebuffer,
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