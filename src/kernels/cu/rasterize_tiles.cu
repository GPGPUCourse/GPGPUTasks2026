#include "../defines.h"
#include "rasterization_helpers.cuh"
#include "rasterization_types.cuh"
#include <cuda_runtime.h>
#include <libgpu/cuda/utils.h>

#include "rasterization_kernels.cuh"

namespace {

using cuda::rasterization::fragmentAt;
using cuda::rasterization::MIN_WARP_MASK_REFERENCES;
using cuda::rasterization::ScreenTriangle;
using cuda::rasterization::SUBPIXEL;
using cuda::rasterization::TRIANGLE_ID_BITS;
using cuda::rasterization::TRIANGLE_ID_LIMIT;
using cuda::rasterization::TRIANGLE_ID_MASK;

__global__ void rasterize_tiles(
    const ScreenTriangle* const __restrict__ triangles,
    const unsigned int* const __restrict__ tile_offsets,
    const unsigned int* const __restrict__ tile_triangle_ids,
    uint64_t* const __restrict__ framebuffer,
    const unsigned int total_triangles,
    const int width,
    const int height)
{
    const unsigned int tile_id = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned int begin = tile_offsets[tile_id];
    const unsigned int end = tile_offsets[tile_id + 1];

    if (begin == end)
        return;

    const bool use_warp_tiles = end - begin >= MIN_WARP_MASK_REFERENCES
        && total_triangles <= TRIANGLE_ID_LIMIT;
    const unsigned int tid = threadIdx.y * TILE_SIZE + threadIdx.x;
    const unsigned int warp = tid / 32;
    const unsigned int lane = tid % 32;

    const int local_x = use_warp_tiles
        ? int((warp % 2) * 8 + lane % 8)
        : int(threadIdx.x);

    const int local_y = use_warp_tiles
        ? int((warp / 2) * 4 + lane / 8)
        : int(threadIdx.y);

    const int x = blockIdx.x * TILE_SIZE + local_x;
    const int y = blockIdx.y * TILE_SIZE + local_y;

    if (x >= width || y >= height)
        return;

    const int px = x * SUBPIXEL + SUBPIXEL / 2;
    const int py = y * SUBPIXEL + SUBPIXEL / 2;

    const size_t pixel = size_t(y) * width + x;
    uint64_t best = framebuffer[pixel];

    for (unsigned int j = begin; j < end; ++j) {
        const unsigned int entry = tile_triangle_ids[j];
        unsigned int triangle_id = entry;

        if (use_warp_tiles) {
            const unsigned int mask = entry >> TRIANGLE_ID_BITS;
            if ((mask & (1u << warp)) == 0u)
                continue;

            triangle_id = entry & TRIANGLE_ID_MASK;
        }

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
    const unsigned int total_triangles,
    const int width,
    const int height,
    const cudaStream_t stream)
{
    ::rasterize_tiles<<<
        work_size.cuGridSize(), work_size.cuBlockSize(), 0, stream>>>(
        triangles, tile_offsets, tile_triangle_ids,
        framebuffer, total_triangles, width, height);

    CUDA_CHECK_KERNEL(stream);
}

}