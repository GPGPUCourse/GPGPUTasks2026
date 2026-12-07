#include "rasterization_helpers.cuh"
#include "rasterization_kernels.cuh"

#include <libgpu/cuda/utils.h>

#include "../defines.h"

namespace {

using cuda::rasterization::insideEdge;
using cuda::rasterization::MIN_WARP_MASK_REFERENCES;
using cuda::rasterization::ScreenTriangle;
using cuda::rasterization::ScreenVertex;
using cuda::rasterization::SUBPIXEL;
using cuda::rasterization::TRIANGLE_ID_BITS;
using cuda::rasterization::TRIANGLE_ID_LIMIT;

struct TileBounds {
    int min_x;
    int min_y;
    int max_x;
    int max_y;
};

__device__ TileBounds getTileBounds(
    const ScreenTriangle& triangle,
    const int tiles_x,
    const int tiles_y)
{
    constexpr int tile_span = TILE_SIZE * SUBPIXEL;

    return {
        triangle.min_x / tile_span,
        triangle.min_y / tile_span,
        min(triangle.max_x / tile_span, tiles_x - 1),
        min(triangle.max_y / tile_span, tiles_y - 1)
    };
}

__device__ unsigned int getWarpMask(
    const ScreenTriangle& triangle, const int tile_x, const int tile_y)
{
    const int tile_left = tile_x * TILE_SIZE * SUBPIXEL + SUBPIXEL / 2;
    const int tile_top = tile_y * TILE_SIZE * SUBPIXEL + SUBPIXEL / 2;

    unsigned int mask = 0u;

    for (unsigned int warp = 0; warp < 8; ++warp) {
        const int left = tile_left + int(warp % 2) * 8 * SUBPIXEL;
        const int top = tile_top + int(warp / 2) * 4 * SUBPIXEL;
        const int right = left + 7 * SUBPIXEL;
        const int bottom = top + 3 * SUBPIXEL;

        const bool overlaps_x = triangle.min_x <= right && triangle.max_x >= left;
        const bool overlaps_y = triangle.min_y <= bottom && triangle.max_y >= top;

        if (overlaps_x && overlaps_y)
            mask |= 1u << warp;
    }

    return mask;
}

__device__ bool tileMayPassEdge(const ScreenVertex& a, const ScreenVertex& b,
    const int left, const int top, const int right, const int bottom)
{
    const int corner_x = b.y > a.y ? left : right;
    const int corner_y = b.x > a.x ? bottom : top;
    return insideEdge(a, b, corner_x, corner_y);
}

template <bool WRITE>
__global__ void count_tile_triangles(
    const ScreenTriangle* const __restrict__ triangles,
    unsigned int* const __restrict__ tile_counts,
    const unsigned int* const __restrict__ tile_offsets,
    unsigned int* const __restrict__ tile_triangle_ids,
    const unsigned int total_triangles,
    const int tiles_x,
    const int tiles_y,
    const int width,
    const int height)
{
    const unsigned int triangle_id = blockIdx.x * blockDim.x + threadIdx.x;

    if (triangle_id >= total_triangles)
        return;

    const ScreenTriangle& triangle = triangles[triangle_id];

    const TileBounds bounds = getTileBounds(triangle, tiles_x, tiles_y);
    const bool check_edges = bounds.max_x - bounds.min_x > 1 || bounds.max_y - bounds.min_y > 1;

    for (int tile_y = bounds.min_y; tile_y <= bounds.max_y; ++tile_y) {
        for (int tile_x = bounds.min_x; tile_x <= bounds.max_x; ++tile_x) {
            if (check_edges) {
                const int top = tile_y * TILE_SIZE * SUBPIXEL + SUBPIXEL / 2;
                const int bottom = (min((tile_y + 1) * TILE_SIZE, height) - 1) * SUBPIXEL + SUBPIXEL / 2;
                const int left = tile_x * TILE_SIZE * SUBPIXEL + SUBPIXEL / 2;
                const int right = (min((tile_x + 1) * TILE_SIZE, width) - 1) * SUBPIXEL + SUBPIXEL / 2;

                if (!tileMayPassEdge(triangle.a, triangle.b, left, top, right, bottom)
                    || !tileMayPassEdge(triangle.b, triangle.c, left, top, right, bottom)
                    || !tileMayPassEdge(triangle.c, triangle.a, left, top, right, bottom))
                    continue;
            }

            const int tile_id = tile_y * tiles_x + tile_x;
            const unsigned int local_index = atomicAdd(&tile_counts[tile_id], 1u);

            if constexpr (WRITE) {
                const unsigned int position = tile_offsets[tile_id] + local_index;

                const unsigned int list_size = tile_offsets[tile_id + 1] - tile_offsets[tile_id];
                const bool use_warp_mask = list_size >= MIN_WARP_MASK_REFERENCES
                    && total_triangles <= TRIANGLE_ID_LIMIT;

                const unsigned int mask = use_warp_mask ? getWarpMask(triangle, tile_x, tile_y) : 0u;
                tile_triangle_ids[position] = triangle_id | (mask << TRIANGLE_ID_BITS);
            }
        }
    }
}
}

namespace cuda::rasterization {

void launch_count_tile_triangles(
    const bool write,
    const gpu::WorkSize& work_size,
    const ScreenTriangle* const __restrict__ triangles,
    unsigned int* const __restrict__ tile_counts,
    const unsigned int* const __restrict__ tile_offsets,
    unsigned int* const __restrict__ tile_triangle_ids,
    const unsigned int total_triangles,
    const int tiles_x,
    const int tiles_y,
    const int width,
    const int height,
    const cudaStream_t stream)
{
    if (write) {
        ::count_tile_triangles<true><<<
            work_size.cuGridSize(), work_size.cuBlockSize(), 0, stream>>>(
            triangles, tile_counts, tile_offsets, tile_triangle_ids,
            total_triangles, tiles_x, tiles_y, width, height);
    } else {
        ::count_tile_triangles<false><<<
            work_size.cuGridSize(), work_size.cuBlockSize(), 0, stream>>>(
            triangles, tile_counts, tile_offsets, tile_triangle_ids,
            total_triangles, tiles_x, tiles_y, width, height);
    }

    CUDA_CHECK_KERNEL(stream);
}
}
