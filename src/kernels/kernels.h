#pragma once

#include <libgpu/vulkan/engine.h>

#include "shared_structs/projection_gpu_shared.h"

struct SceneGeometry;

namespace cpu {
image8u sw_rasterize_normals(const SceneGeometry &scene, const ProjectionGPU &projection, int width, int height);
}

namespace cuda {
void aplusb(const gpu::WorkSize& workSize, const gpu::gpu_mem_32u& a, const gpu::gpu_mem_32u& b, gpu::gpu_mem_32u& c, unsigned int n);
void sw_rasterize_normals(const gpu::WorkSize &work_size, const gpu::gpu_mem_32f &vertices,
    const gpu::gpu_mem_32u &faces, const gpu::gpu_mem_64u &framebuffer,
    const ProjectionGPU &projection, unsigned int nfaces, int width, int height);
}

namespace ocl {
const ProgramBinaries& getAplusB();
const ProgramBinaries& getSWRasterizeNormals(bool use_split_depth_test);

class RasterizationTileLists {
public:
    RasterizationTileLists();

    bool build(
        const gpu::gpu_mem_32f &vertices,
        const gpu::gpu_mem_32u &faces,
        const ProjectionGPU &projection,
        unsigned int face_count,
        int width,
        int height);

    const gpu::gpu_mem_32u& tileOffsets() const {
        return tile_offsets_;
    }
    
    const gpu::gpu_mem_32u& triangleIds() const {
        return triangle_ids_;
    }

private:
    KernelSource bin_triangles_;
    gpu::gpu_mem_32u tile_write_heads_;
    gpu::gpu_mem_32u tile_offsets_;
    gpu::gpu_mem_32u triangle_ids_;
    std::vector<unsigned int> tile_offsets_cpu_;
};
}

namespace avk2 {
const ProgramBinaries& getAplusB();
const ProgramBinaries& getSWRasterizeNormals();

std::vector<const ProgramBinaries*> getHWRasterizeNormals();
}
