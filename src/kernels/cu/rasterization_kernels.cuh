#pragma once

#include <cuda_runtime.h>
#include <libgpu/work_size.h>

#include "../shared_structs/projection_gpu_shared.h"
#include "rasterization_types.cuh"

namespace cuda::rasterization {

void launch_rasterize_normals(
    const gpu::WorkSize& work_size,
    const float* const __restrict__ vertices,
    const unsigned int* const __restrict__ faces,
    uint64_t* const __restrict__ framebuffer,
    const ProjectionGPU& projection,
    const unsigned int nfaces,
    const int width,
    const int height,
    const cudaStream_t stream);

void launch_prepare_screen_triangles(
    const bool write,
    const gpu::WorkSize& work_size,
    const float* const __restrict__ vertices,
    const unsigned int* const __restrict__ faces,
    unsigned int* const __restrict__ triangle_counts,
    const unsigned int* const __restrict__ triangle_offsets,
    ScreenTriangle* const __restrict__ triangles,
    uint64_t* const __restrict__ framebuffer,
    const ProjectionGPU& projection,
    const unsigned int nfaces,
    const int width,
    const int height,
    const cudaStream_t stream);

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
    const cudaStream_t stream);

void launch_rasterize_tiles(
    const gpu::WorkSize& work_size,
    const ScreenTriangle* const __restrict__ triangles,
    const unsigned int* const __restrict__ tile_offsets,
    const unsigned int* const __restrict__ tile_triangle_ids,
    uint64_t* const __restrict__ framebuffer,
    const unsigned int total_triangles,
    const int width,
    const int height,
    const cudaStream_t stream);

}
