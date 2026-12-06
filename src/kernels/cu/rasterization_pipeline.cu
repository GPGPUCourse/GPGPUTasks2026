#include <libgpu/context.h>
#include <thrust/fill.h>
#include <thrust/system/cuda/execution_policy.h>

#include "../defines.h"
#include "../kernels.h"
#include "build_offsets.cuh"
#include "rasterization_kernels.cuh"

namespace cuda {

void sw_rasterize_normals(const gpu::WorkSize& work_size, const gpu::gpu_mem_32f& vertices,
    const gpu::gpu_mem_32u& faces, const gpu::gpu_mem_64u& framebuffer,
    const ProjectionGPU& projection, const unsigned int nfaces, const int width, const int height,
    const int tile_size, const int direct_max_pixels)
{
    const gpu::Context context;
    const cudaStream_t stream = context.cudaStream();

    if (tile_size == 0) {
        rasterization::launch_rasterize_normals(work_size,
            vertices.cuptr(), faces.cuptr(), framebuffer.cuptr(),
            projection, nfaces, width, height, stream);
        return;
    }

    const gpu::gpu_mem_32u triangle_counts(nfaces);
    const gpu::gpu_mem_32u triangle_offsets(size_t(nfaces) + 1);

    rasterization::launch_prepare_screen_triangles(false, work_size,
        vertices.cuptr(), faces.cuptr(),
        triangle_counts.cuptr(), nullptr, nullptr, framebuffer.cuptr(),
        projection, nfaces, width, height, direct_max_pixels, stream);

    rasterization::build_offsets(
        triangle_counts.cuptr(),
        triangle_offsets.cuptr(),
        nfaces,
        stream);

    unsigned int total_triangles = 0;
    triangle_offsets.readN(&total_triangles, 1, nfaces);
    if (total_triangles == 0)
        return;

    const gpu::shared_device_buffer_typed<rasterization::ScreenTriangle> triangles(
        total_triangles);

    const gpu::WorkSize raster_work_size(tile_size, tile_size, width, height);
    const int tiles_x = raster_work_size.cuGridSize().x;
    const int tiles_y = raster_work_size.cuGridSize().y;
    const unsigned int tile_count = tiles_x * tiles_y;

    int tile_span_shift = 0;
    for (int tile_span = tile_size * rasterization::SUBPIXEL; tile_span > 1; tile_span >>= 1)
        ++tile_span_shift;

    const gpu::gpu_mem_32u tile_counts(tile_count);

    const auto policy = thrust::cuda::par.on(stream);
    thrust::fill_n(policy, tile_counts.cuptr(), tile_count, 0u);

    const gpu::WorkSize triangle_work_size(
        GROUP_SIZE, total_triangles);

    rasterization::launch_prepare_screen_triangles(true, work_size,
        vertices.cuptr(), faces.cuptr(),
        nullptr, triangle_offsets.cuptr(), triangles.cuptr(), nullptr,
        projection, nfaces, width, height, direct_max_pixels, stream);

    rasterization::launch_count_tile_triangles(
        false, triangle_work_size,
        triangles.cuptr(), tile_counts.cuptr(),
        nullptr, nullptr,
        total_triangles, tiles_x, tiles_y, tile_span_shift, stream);

    const gpu::gpu_mem_32u tile_offsets(size_t(tile_count) + 1);

    rasterization::build_offsets(
        tile_counts.cuptr(),
        tile_offsets.cuptr(),
        tile_count,
        stream);

    unsigned int total_references = 0;
    tile_offsets.readN(&total_references, 1, tile_count);

    const gpu::gpu_mem_32u tile_triangle_ids(total_references);

    thrust::fill_n(policy, tile_counts.cuptr(), tile_count, 0u);

    rasterization::launch_count_tile_triangles(
        true, triangle_work_size,
        triangles.cuptr(), tile_counts.cuptr(),
        tile_offsets.cuptr(), tile_triangle_ids.cuptr(),
        total_triangles, tiles_x, tiles_y, tile_span_shift, stream);

    rasterization::launch_rasterize_tiles(
        raster_work_size,
        triangles.cuptr(),
        tile_offsets.cuptr(),
        tile_triangle_ids.cuptr(),
        framebuffer.cuptr(),
        width,
        height,
        stream);
}

}
