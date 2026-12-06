#include "rasterization_kernels.cuh"

#include <libgpu/cuda/utils.h>

#include "mesh_helpers.cuh"
#include "rasterization_helpers.cuh"

namespace {

using cuda::rasterization::clipTriangle;
using cuda::rasterization::loadFace;
using cuda::rasterization::loadVertex;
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

__device__ bool prepareScreenTriangle(
    const ScreenVertex a, ScreenVertex b, ScreenVertex c,
    const uint32_t color, ScreenTriangle& result)
{
    int64_t area = int64_t(b.x - a.x) * (c.y - a.y)
        - int64_t(b.y - a.y) * (c.x - a.x);

    if (area == 0)
        return false;

    const int min_x = min(a.x, min(b.x, c.x));
    const int max_x = max(a.x, max(b.x, c.x));

    const int min_y = min(a.y, min(b.y, c.y));
    const int max_y = max(a.y, max(b.y, c.y));

    if (firstPixel(min_x) == firstPixel(max_x)
        || firstPixel(min_y) == firstPixel(max_y))
        return false;

    if (area < 0) {
        const ScreenVertex tmp = b;
        b = c;
        c = tmp;
        area = -area;
    }

    const int pixel_x = firstPixel(min_x);
    const int pixel_y = firstPixel(min_y);

    const int end_x = firstPixel(max_x);
    const int end_y = firstPixel(max_y);

    const int candidate_count = (end_x - pixel_x) * (end_y - pixel_y);

    if (candidate_count <= 2) {
        bool covered = false;

        for (int y = pixel_y; y < end_y; ++y) {
            for (int x = pixel_x; x < end_x; ++x) {
                const int px = x * SUBPIXEL + SUBPIXEL / 2;
                const int py = y * SUBPIXEL + SUBPIXEL / 2;

                covered = covered
                    || (insideEdge(a, b, px, py)
                        && insideEdge(b, c, px, py)
                        && insideEdge(c, a, px, py));
            }
        }

        if (!covered)
            return false;
    }

    const float dzdx = ((b.z - a.z) * (c.y - a.y)
                           - (c.z - a.z) * (b.y - a.y))
        / float(area);

    const float dzdy = ((b.x - a.x) * (c.z - a.z)
                           - (c.x - a.x) * (b.z - a.z))
        / float(area);

    result = {
        a, b, c, dzdx, dzdy, color,
        min_x, min_y, max_x, max_y
    };
    return true;
}

template <bool WRITE>
__device__ void appendScreenTriangle(
    const ScreenVertex a, const ScreenVertex b, const ScreenVertex c,
    const uint32_t color, ScreenTriangle* const output,
    unsigned int& count)
{
    ScreenTriangle triangle;

    if (!prepareScreenTriangle(a, b, c, color, triangle))
        return;

    if constexpr (WRITE)
        output[count] = triangle;

    ++count;
}

template <bool WRITE>
__device__ unsigned int prepareTriangles(
    const float4 a, const float4 b, const float4 c,
    const int width, const int height,
    const uint32_t color, ScreenTriangle* const output)
{
    float4 polygon[9];
    const int size = clipTriangle(a, b, c, polygon);

    if (size == 0)
        return 0;

    unsigned int count = 0;
    const ScreenVertex first = toScreen(polygon[0], width, height);

    for (int i = 2; i < size; ++i) {
        appendScreenTriangle<WRITE>(
            first,
            toScreen(polygon[i - 1], width, height),
            toScreen(polygon[i], width, height),
            color, output, count);
    }

    return count;
}

template <bool WRITE>
__global__ void prepare_screen_triangles(
    const float* const vertices,
    const unsigned int* const faces,
    unsigned int* const triangle_counts,
    const unsigned int* const triangle_offsets,
    ScreenTriangle* const triangles,
    const ProjectionGPU projection,
    const unsigned int nfaces,
    const int width,
    const int height)
{
    const unsigned int face_id = blockIdx.x * blockDim.x + threadIdx.x;

    if (face_id >= nfaces)
        return;

    if constexpr (WRITE) {
        if (triangle_offsets[face_id] == triangle_offsets[face_id + 1])
            return;
    }

    const uint3 face = loadFace(faces, face_id);

    const float3 a = loadVertex(vertices, face.x);
    const float3 b = loadVertex(vertices, face.y);
    const float3 c = loadVertex(vertices, face.z);

    uint32_t color = 0u;
    ScreenTriangle* output = nullptr;

    if constexpr (WRITE) {
        color = shadeFragment(a, b, c);
        output = triangles + triangle_offsets[face_id];
    }

    const unsigned int count = prepareTriangles<WRITE>(
        project(projection, a),
        project(projection, b),
        project(projection, c),
        width, height, color, output);

    if constexpr (!WRITE)
        triangle_counts[face_id] = count;
}

}

namespace cuda::rasterization {

void launch_prepare_screen_triangles(
    const bool write,
    const gpu::WorkSize& work_size,
    const float* const vertices,
    const unsigned int* const faces,
    unsigned int* const triangle_counts,
    const unsigned int* const triangle_offsets,
    ScreenTriangle* const triangles,
    const ProjectionGPU& projection,
    const unsigned int nfaces,
    const int width,
    const int height,
    const cudaStream_t stream)
{
    if (write) {
        ::prepare_screen_triangles<true><<<
            work_size.cuGridSize(), work_size.cuBlockSize(), 0, stream>>>(
            vertices, faces, triangle_counts, triangle_offsets, triangles,
            projection, nfaces, width, height);
    } else {
        ::prepare_screen_triangles<false><<<
            work_size.cuGridSize(), work_size.cuBlockSize(), 0, stream>>>(
            vertices, faces, triangle_counts, triangle_offsets, triangles,
            projection, nfaces, width, height);
    }

    CUDA_CHECK_KERNEL(stream);
}

}
