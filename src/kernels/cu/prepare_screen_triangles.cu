#include "rasterization_kernels.cuh"

#include <libgpu/cuda/utils.h>

#include "mesh_helpers.cuh"
#include "rasterization_helpers.cuh"

namespace {

using cuda::rasterization::clipTriangle;
using cuda::rasterization::fragmentAt;
using cuda::rasterization::loadFace;
using cuda::rasterization::loadVertex;
using cuda::rasterization::NO_FRAGMENT;
using cuda::rasterization::project;
using cuda::rasterization::ScreenTriangle;
using cuda::rasterization::ScreenVertex;
using cuda::rasterization::shadeFragment;
using cuda::rasterization::SUBPIXEL;
using cuda::rasterization::toScreen;

__device__ int firstPixel(const int coordinate)
{
    return (coordinate + SUBPIXEL / 2 - 1) / SUBPIXEL;
}

struct PixelBounds {
    int begin_x, begin_y;
    int end_x, end_y;
};

__device__ void rasterizeSmallTriangle(
    const ScreenTriangle& triangle, const PixelBounds& pixels,
    uint64_t* const __restrict__ framebuffer, const int width)
{
    for (int y = pixels.begin_y; y < pixels.end_y; ++y) {
        const int py = y * SUBPIXEL + SUBPIXEL / 2;

        for (int x = pixels.begin_x; x < pixels.end_x; ++x) {
            const int px = x * SUBPIXEL + SUBPIXEL / 2;
            const uint64_t fragment = fragmentAt(triangle, px, py);

            if (fragment != NO_FRAGMENT) {
                atomicMin(
                    reinterpret_cast<unsigned long long*>(framebuffer + size_t(y) * width + x),
                    static_cast<unsigned long long>(fragment));
            }
        }
    }
}

template <bool WRITE>
__device__ unsigned int prepareTriangles(
    const float3 a, const float3 b, const float3 c,
    const ProjectionGPU& projection, const int width, const int height,
    const int direct_max_pixels,
    ScreenTriangle* const __restrict__ output, uint64_t* const __restrict__ framebuffer)
{
    float4 polygon[9];
    const int size = clipTriangle(
        project(projection, a), project(projection, b), project(projection, c), polygon);

    if (size == 0)
        return 0;

    unsigned int count = 0;
    uint32_t color = 0;
    bool shaded = false;
    const ScreenVertex first = toScreen(polygon[0], width, height);

    for (int i = 2; i < size; ++i) {
        ScreenVertex second = toScreen(polygon[i - 1], width, height);
        ScreenVertex third = toScreen(polygon[i], width, height);

        int64_t area = int64_t(second.x - first.x) * (third.y - first.y)
            - int64_t(second.y - first.y) * (third.x - first.x);
        if (area == 0)
            continue;

        const int min_x = min(first.x, min(second.x, third.x));
        const int min_y = min(first.y, min(second.y, third.y));
        const int max_x = max(first.x, max(second.x, third.x));
        const int max_y = max(first.y, max(second.y, third.y));

        const PixelBounds pixels {
            firstPixel(min_x), firstPixel(min_y), firstPixel(max_x), firstPixel(max_y)
        };
        const int pixel_width = pixels.end_x - pixels.begin_x;
        const int pixel_height = pixels.end_y - pixels.begin_y;
        if (pixel_width == 0 || pixel_height == 0)
            continue;

        const bool small = int64_t(pixel_width) * pixel_height <= direct_max_pixels;
        if constexpr (WRITE) {
            if (small)
                continue;
        } else {
            if (!small) {
                ++count;
                continue;
            }
        }

        if (area < 0) {
            const ScreenVertex tmp = second;
            second = third;
            third = tmp;
            area = -area;
        }

        if (!shaded) {
            color = shadeFragment(a, b, c);
            shaded = true;
        }

        const float dzdx = ((second.z - first.z) * (third.y - first.y)
                               - (third.z - first.z) * (second.y - first.y))
            / float(area);
        const float dzdy = ((second.x - first.x) * (third.z - first.z)
                               - (third.x - first.x) * (second.z - first.z))
            / float(area);

        const ScreenTriangle triangle {
            first, second, third, dzdx, dzdy, color,
            min_x, min_y, max_x, max_y
        };

        if constexpr (WRITE)
            output[count++] = triangle;
        else
            rasterizeSmallTriangle(triangle, pixels, framebuffer, width);
    }

    return count;
}

template <bool WRITE>
__global__ void prepare_screen_triangles(
    const float* const __restrict__ vertices,
    const unsigned int* const __restrict__ faces,
    unsigned int* const __restrict__ triangle_counts,
    const unsigned int* const __restrict__ triangle_offsets,
    ScreenTriangle* const __restrict__ triangles,
    uint64_t* const __restrict__ framebuffer,
    const __grid_constant__ ProjectionGPU projection,
    const unsigned int nfaces,
    const int width,
    const int height,
    const int direct_max_pixels)
{
    const unsigned int face_id = blockIdx.x * blockDim.x + threadIdx.x;

    if (face_id >= nfaces)
        return;

    const unsigned int offset = WRITE ? triangle_offsets[face_id] : 0;
    if constexpr (WRITE) {
        if (offset == triangle_offsets[face_id + 1])
            return;
    }

    const uint3 face = loadFace(faces, face_id);

    const float3 a = loadVertex(vertices, face.x);
    const float3 b = loadVertex(vertices, face.y);
    const float3 c = loadVertex(vertices, face.z);

    ScreenTriangle* const output = WRITE ? triangles + offset : nullptr;
    const unsigned int count = prepareTriangles<WRITE>(
        a, b, c, projection, width, height, direct_max_pixels, output, framebuffer);

    if constexpr (!WRITE)
        triangle_counts[face_id] = count;
}

}

namespace cuda::rasterization {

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
    const int direct_max_pixels,
    const cudaStream_t stream)
{
    if (write) {
        ::prepare_screen_triangles<true><<<
            work_size.cuGridSize(), work_size.cuBlockSize(), 0, stream>>>(
            vertices, faces, triangle_counts, triangle_offsets, triangles, framebuffer,
            projection, nfaces, width, height, direct_max_pixels);
    } else {
        ::prepare_screen_triangles<false><<<
            work_size.cuGridSize(), work_size.cuBlockSize(), 0, stream>>>(
            vertices, faces, triangle_counts, triangle_offsets, triangles, framebuffer,
            projection, nfaces, width, height, direct_max_pixels);
    }

    CUDA_CHECK_KERNEL(stream);
}

}
