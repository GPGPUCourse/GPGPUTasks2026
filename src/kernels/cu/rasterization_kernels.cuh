#pragma once

#include <cuda_runtime.h>
#include <libgpu/work_size.h>

#include "../shared_structs/projection_gpu_shared.h"
#include "rasterization_types.cuh"

namespace cuda::rasterization {

void launch_rasterize_normals(
    const gpu::WorkSize& work_size,
    const float* const vertices,
    const unsigned int* const faces,
    uint64_t* const framebuffer,
    const ProjectionGPU& projection,
    const unsigned int nfaces,
    const int width,
    const int height,
    const cudaStream_t stream);

void launch_prepare_screen_triangles(
    const bool write,
    const gpu::WorkSize& work_size,
    const float* const vertices,
    const unsigned int* const faces,
    unsigned int* const triangle_counts,
    const unsigned int* const triangle_offsets,
    ScreenTriangle* const triangles,
    uint64_t* const framebuffer,
    const ProjectionGPU& projection,
    const unsigned int nfaces,
    const int width,
    const int height,
    const cudaStream_t stream);

void launch_count_tile_triangles(
    const bool write,
    const gpu::WorkSize& work_size,
    const ScreenTriangle* const triangles,
    unsigned int* const tile_counts,
    const unsigned int* const tile_offsets,
    unsigned int* const tile_triangle_ids,
    const unsigned int total_triangles,
    const int tiles_x,
    const int tiles_y,
    const cudaStream_t stream);

void launch_rasterize_tiles(
    const gpu::WorkSize& work_size,
    const ScreenTriangle* const triangles,
    const unsigned int* const tile_offsets,
    const unsigned int* const tile_triangle_ids,
    uint64_t* const framebuffer,
    const int width,
    const int height,
    const cudaStream_t stream);

}
