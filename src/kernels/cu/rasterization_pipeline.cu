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
    const ProjectionGPU& projection, const unsigned int nfaces, const int width, const int height)
{
    const gpu::Context context;
    const cudaStream_t stream = context.cudaStream();
    const gpu::gpu_mem_32u triangle_counts(nfaces);
    const gpu::gpu_mem_32u triangle_offsets(size_t(nfaces) + 1);

    rasterization::launch_prepare_screen_triangles(false, work_size,
        vertices.cuptr(), faces.cuptr(),
        triangle_counts.cuptr(), nullptr, nullptr,
        projection, nfaces, width, height, stream);

    const auto policy = thrust::cuda::par.on(stream);

    rasterization::build_offsets(
        triangle_counts.cuptr(),
        triangle_offsets.cuptr(),
        nfaces,
        stream);

    unsigned int total_triangles = 0;
    triangle_offsets.readN(&total_triangles, 1, nfaces);

    const gpu::shared_device_buffer_typed<rasterization::ScreenTriangle> triangles(
        total_triangles);

    const int tiles_x = (width + TILE_SIZE - 1) / TILE_SIZE;
    const int tiles_y = (height + TILE_SIZE - 1) / TILE_SIZE;
    const unsigned int tile_count = tiles_x * tiles_y;

    const gpu::gpu_mem_32u tile_counts(tile_count);

    thrust::fill_n(policy, tile_counts.cuptr(), tile_count, 0u);

    const gpu::WorkSize triangle_work_size(
        GROUP_SIZE, total_triangles);

    if (total_triangles > 0) {
        rasterization::launch_prepare_screen_triangles(true, work_size,
            vertices.cuptr(), faces.cuptr(),
            nullptr, triangle_offsets.cuptr(), triangles.cuptr(),
            projection, nfaces, width, height, stream);

        rasterization::launch_count_tile_triangles(
            false, triangle_work_size,
            triangles.cuptr(), tile_counts.cuptr(),
            nullptr, nullptr,
            total_triangles, tiles_x, tiles_y, stream);
    }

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

    if (total_triangles > 0) {
        rasterization::launch_count_tile_triangles(
            true, triangle_work_size,
            triangles.cuptr(), tile_counts.cuptr(),
            tile_offsets.cuptr(), tile_triangle_ids.cuptr(),
            total_triangles, tiles_x, tiles_y, stream);

        const gpu::WorkSize raster_work_size(
            TILE_SIZE, TILE_SIZE, width, height);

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

}
