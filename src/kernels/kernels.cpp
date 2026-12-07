#include "kernels.h"
#include "defines.h"

#include "cl/generated_kernels/aplusb.h"
#include "vk/generated_kernels/aplusb_comp.h"

#include "cl/generated_kernels/sw_rasterize_normals.h"
#include "cl/generated_kernels/sw_rasterize_normals_RASTERIZE_SPLIT_DEPTH_TEST.h"
#include "vk/generated_kernels/sw_rasterize_normals_comp.h"
#include "vk/generated_kernels/hw_rasterize_normals_vert.h"
#include "vk/generated_kernels/hw_rasterize_normals_frag.h"

#include <algorithm>
#include <limits>
#include <new>

#ifndef CUDA_SUPPORT
namespace cuda {
void aplusb(const gpu::WorkSize& workSize,
    const gpu::gpu_mem_32u& a, const gpu::gpu_mem_32u& b, gpu::gpu_mem_32u& c, unsigned int n)
{
    // dummy implementation if CUDA_SUPPORT is disabled
    rassert(false, 54623523412413);
}
} // namespace cuda
#endif

namespace ocl {
const ProgramBinaries& getSWRasterizeNormals(bool use_split_depth_test)
{
    return use_split_depth_test
        ? opencl_binaries_sw_rasterize_normals_RASTERIZE_SPLIT_DEPTH_TEST
        : opencl_binaries_sw_rasterize_normals;
}

RasterizationTileLists::RasterizationTileLists()
    : bin_triangles_(getSWRasterizeNormals(true), "bin_rasterize_triangles")
{}

bool RasterizationTileLists::build(
    const gpu::gpu_mem_32f &vertices,
    const gpu::gpu_mem_32u &faces,
    const ProjectionGPU &projection,
    unsigned int face_count,
    int width,
    int height)
{
    if (width <= 0 || height <= 0) {
        return false;
    }

    const size_t tile_columns = div_ceil(size_t(width), size_t(RASTER_TILE_SIZE));
    const size_t tile_rows = div_ceil(size_t(height), size_t(RASTER_TILE_SIZE));
    const size_t tile_count = tile_columns * tile_rows;
    const uint64_t max_buffer_entries = 
        gpu::Context().cl()->deviceInfo().max_mem_alloc_size / sizeof(unsigned int);

    if (tile_count >= max_buffer_entries) {
        return false;
    }

    try {
        tile_write_heads_.resizeN(tile_count);
        tile_offsets_.resizeN(tile_count + 1);

        if (triangle_ids_.number() == 0) {
            triangle_ids_.resizeN(1);
        }

        tile_offsets_cpu_.assign(tile_count + 1, 0);
        const gpu::WorkSize work_size(GROUP_SIZE, face_count);

        if (face_count != 0) {
            tile_write_heads_.writeN(tile_offsets_cpu_.data(), tile_count);

            bin_triangles_.exec(
                work_size,
                vertices,
                faces,
                projection,
                face_count,
                width,
                height,
                tile_write_heads_,
                triangle_ids_,
                0u);

            tile_write_heads_.readN(
                tile_offsets_cpu_.data() + 1,
                tile_count);
        }

        const uint64_t max_reference_count = std::min<uint64_t>(
            max_buffer_entries,
            std::numeric_limits<unsigned int>::max());

        uint64_t reference_count = 0;
        for (size_t index = 1; index <= tile_count; ++index) {
            reference_count += tile_offsets_cpu_[index];
            if (reference_count > max_reference_count) {
                return false;
            }

            tile_offsets_cpu_[index] = static_cast<unsigned int>(reference_count);
        }

        tile_offsets_.writeN(tile_offsets_cpu_.data(), tile_count + 1);
        if (reference_count == 0) {
            return true;
        }

        if (reference_count > triangle_ids_.number()) {
            triangle_ids_.resizeN(static_cast<size_t>(reference_count));
        }

        tile_write_heads_.writeN(tile_offsets_cpu_.data(), tile_count);

        bin_triangles_.exec(
            work_size,
            vertices,
            faces,
            projection,
            face_count,
            width,
            height,
            tile_write_heads_,
            triangle_ids_, 1u);

        return true;
    } catch (const gpu::gpu_bad_alloc &) {
        return false;
    } catch (const std::bad_alloc &) {
        return false;
    }
}

const ocl::ProgramBinaries& getAplusB()
{
    return opencl_binaries_aplusb;
}
} // namespace ocl

namespace avk2 {
const ProgramBinaries& getSWRasterizeNormals() { return vulkan_binaries_sw_rasterize_normals_comp; }
std::vector<const ProgramBinaries*> getHWRasterizeNormals()
{
    return {&vulkan_binaries_hw_rasterize_normals_vert, &vulkan_binaries_hw_rasterize_normals_frag};
}

const ProgramBinaries& getAplusB()
{
    return vulkan_binaries_aplusb_comp;
}
} // namespace avk2
