#include "rasterization_kernels.cuh"

#include <libgpu/cuda/utils.h>

namespace {

using cuda::rasterization::ScreenTriangle;

struct TileBounds {
    int min_x;
    int min_y;
    int max_x;
    int max_y;
};

__device__ TileBounds getTileBounds(
    const ScreenTriangle& triangle,
    const int tiles_x,
    const int tiles_y,
    const int tile_span_shift)
{
    const int min_x = min(triangle.a.x, min(triangle.b.x, triangle.c.x));
    const int min_y = min(triangle.a.y, min(triangle.b.y, triangle.c.y));

    const int max_x = max(triangle.a.x, max(triangle.b.x, triangle.c.x));
    const int max_y = max(triangle.a.y, max(triangle.b.y, triangle.c.y));

    return {
        min_x >> tile_span_shift,
        min_y >> tile_span_shift,
        min(max_x >> tile_span_shift, tiles_x - 1),
        min(max_y >> tile_span_shift, tiles_y - 1)
    };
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
    const int tile_span_shift)
{
    const unsigned int triangle_id = blockIdx.x * blockDim.x + threadIdx.x;

    if (triangle_id >= total_triangles)
        return;

    const TileBounds bounds = getTileBounds(
        triangles[triangle_id], tiles_x, tiles_y, tile_span_shift);

    for (int tile_y = bounds.min_y; tile_y <= bounds.max_y; ++tile_y) {
        for (int tile_x = bounds.min_x; tile_x <= bounds.max_x; ++tile_x) {
            const int tile_id = tile_y * tiles_x + tile_x;

            const unsigned int local_index = atomicAdd(&tile_counts[tile_id], 1u);

            if constexpr (WRITE) {
                const unsigned int position = tile_offsets[tile_id] + local_index;

                tile_triangle_ids[position] = triangle_id;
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
    const int tile_span_shift,
    const cudaStream_t stream)
{
    if (write) {
        ::count_tile_triangles<true><<<
            work_size.cuGridSize(), work_size.cuBlockSize(), 0, stream>>>(
            triangles, tile_counts, tile_offsets, tile_triangle_ids,
            total_triangles, tiles_x, tiles_y, tile_span_shift);
    } else {
        ::count_tile_triangles<false><<<
            work_size.cuGridSize(), work_size.cuBlockSize(), 0, stream>>>(
            triangles, tile_counts, tile_offsets, tile_triangle_ids,
            total_triangles, tiles_x, tiles_y, tile_span_shift);
    }

    CUDA_CHECK_KERNEL(stream);
}
}
