#include <cuda_runtime.h>

#include <libgpu/cuda/utils.h>

#include "mesh_helpers.cuh"
#include "rasterization_helpers.cuh"
#include "rasterization_kernels.cuh"

namespace {

using cuda::rasterization::clamp01;
using cuda::rasterization::clipTriangle;
using cuda::rasterization::loadFace;
using cuda::rasterization::loadVertex;
using cuda::rasterization::project;
using cuda::rasterization::ScreenVertex;
using cuda::rasterization::shadeFragment;
using cuda::rasterization::SUBPIXEL;
using cuda::rasterization::toScreen;

constexpr int HALF_PIXEL = SUBPIXEL / 2;

__device__ int firstRow(const int y)
{
    return (y - HALF_PIXEL + SUBPIXEL - 1) / SUBPIXEL;
}

struct EdgeWalker {
    int first, end;
    bool left;
    int x, step;
    int64_t error, stepError, divisor;

    __device__ EdgeWalker(ScreenVertex a, ScreenVertex b)
        : left(a.y > b.y)
    {
        if (left) {
            const auto tmp = a;
            a = b;
            b = tmp;
        }
        first = firstRow(a.y);
        end = firstRow(b.y);
        if (first == end)
            return;
        const int64_t dx = b.x - a.x, dy = b.y - a.y;
        divisor = dy * SUBPIXEL;
        const int64_t n = (a.x - HALF_PIXEL) * dy + dx * (first * SUBPIXEL + HALF_PIXEL - a.y);
        x = floorQuotient(n, divisor, error);
        step = floorQuotient(dx * SUBPIXEL, divisor, stepError);
    }

    __device__ static int floorQuotient(const int64_t n, const int64_t d, int64_t& remainder)
    {
        int q = static_cast<int>(n / d);
        remainder = n % d;
        if (remainder < 0) {
            --q;
            remainder += d;
        }
        return q;
    }

    __device__ int ceilX() const { return x + (error != 0); }

    __device__ void next()
    {
        x += step;
        error += stepError;
        if (error >= divisor) {
            ++x;
            error -= divisor;
        }
    }
};

__device__ void rasterizeScreenTriangle(const ScreenVertex a, ScreenVertex b, ScreenVertex c,
    const int width, const int height, const uint32_t color, uint64_t* const framebuffer)
{
    int64_t area = int64_t(b.x - a.x) * (c.y - a.y) - int64_t(b.y - a.y) * (c.x - a.x);
    if (area == 0)
        return;
    if (area < 0) {
        const auto tmp = b;
        b = c;
        c = tmp;
        area = -area;
    }
    const float dzdx = ((b.z - a.z) * (c.y - a.y) - (c.z - a.z) * (b.y - a.y)) / float(area);
    const float dzdy = ((b.x - a.x) * (c.z - a.z) - (c.x - a.x) * (b.z - a.z)) / float(area);
    EdgeWalker edges[] = { { a, b }, { b, c }, { c, a } };
    const int first = firstRow(min(a.y, min(b.y, c.y)));
    const int end = min(height, firstRow(max(a.y, max(b.y, c.y))));
    for (int y = first; y < end; ++y) {
        int left = 0, right = width;
        for (auto& edge : edges) {
            if (y < edge.first || y >= edge.end)
                continue;
            if (edge.left)
                left = max(0, edge.ceilX());
            else
                right = min(width, edge.ceilX());
            edge.next();
        }
        // Top-left fill rule: include the left and top edges, exclude right and bottom.
        const float row_depth = fmaf(dzdy, float(y * SUBPIXEL + HALF_PIXEL - a.y), a.z);
        for (int x = left; x < right; ++x) {
            const float depth = clamp01(fmaf(dzdx, float(x * SUBPIXEL + HALF_PIXEL - a.x), row_depth));
            // Nonnegative float bits sort as integers. Update depth and RGB together.
            const auto fragment = (static_cast<unsigned long long>(__float_as_uint(depth)) << 32) | color;
            atomicMin((unsigned long long*)&framebuffer[size_t(y) * width + x], fragment);
        }
    }
}

__device__ void rasterizeTriangle(
    const float4 a, const float4 b, const float4 c,
    const int width, const int height,
    const uint32_t color, uint64_t* const framebuffer)
{
    float4 polygon[9];
    const int size = clipTriangle(a, b, c, polygon);

    if (size == 0)
        return;

    const ScreenVertex first = toScreen(polygon[0], width, height);

    for (int i = 2; i < size; ++i) {
        rasterizeScreenTriangle(
            first,
            toScreen(polygon[i - 1], width, height),
            toScreen(polygon[i], width, height),
            width, height, color, framebuffer);
    }
}

__global__ void sw_rasterize_normals(const float* const __restrict__ vertices, const unsigned int* const __restrict__ faces,
    uint64_t* const __restrict__ framebuffer, const ProjectionGPU projection,
    const unsigned int nfaces, const int width, const int height)
{
    const unsigned int face_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (face_id >= nfaces)
        return;
    const uint3 face = loadFace(faces, face_id);
    const float3 v0 = loadVertex(vertices, face.x);
    const float3 v1 = loadVertex(vertices, face.y);
    const float3 v2 = loadVertex(vertices, face.z);
    // A flat normal is the same for every fragment of this triangle.
    const uint32_t color = shadeFragment(v0, v1, v2);
    rasterizeTriangle(project(projection, v0), project(projection, v1), project(projection, v2),
        width, height, color, framebuffer);
}

}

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
    const cudaStream_t stream)
{
    ::sw_rasterize_normals<<<work_size.cuGridSize(), work_size.cuBlockSize(), 0, stream>>>(
        vertices, faces, framebuffer, projection, nfaces, width, height);
    CUDA_CHECK_KERNEL(stream);
}

}
