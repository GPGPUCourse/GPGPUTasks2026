#include <cuda_runtime.h>

#include <libgpu/context.h>
#include <libgpu/cuda/utils.h>
#include <libgpu/device_memory_pool.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>

#include "../kernels.h"
#include "mesh_helpers.cu"

// Include after libgpu's cuda namespace declarations (this introduces cuda::std).
#include <cuda/atomic>

namespace {

constexpr int SUBPIXEL_BITS = 8;
constexpr int SUBPIXEL = 1 << SUBPIXEL_BITS;
constexpr int HALF_PIXEL = SUBPIXEL / 2;
constexpr int64_t PIXEL_AREA = 2 * SUBPIXEL * SUBPIXEL; // signedArea is twice the area
constexpr int BLOCK = 128;

struct ScreenVertex {
    int x, y; // fixed-point screen coordinates, Y points down
    float z;  // post-divide depth, affine in screen space
};

__device__ float projectRow(const float *row, float3 p)
{
    return fmaf(row[0], p.x, fmaf(row[1], p.y, fmaf(row[2], p.z, row[3])));
}

__device__ float4 project(const ProjectionGPU &projection, float3 p)
{
    const auto &r = projection.rows;
    return {projectRow(r[0], p), projectRow(r[1], p), projectRow(r[2], p), projectRow(r[3], p)};
}

__device__ float clamp01(float x) { return x > 0.0f ? fminf(1.0f, x) : 0.0f; }

__device__ uint32_t encodeNormal(float n)
{
    return static_cast<uint32_t>(roundf(255.0f * clamp01(0.5f * n + 0.5f)));
}

__device__ uint32_t shadeFragment(float3 a, float3 b, float3 c)
{
    const float3 u{b.x - a.x, b.y - a.y, b.z - a.z};
    const float3 v{c.x - a.x, c.y - a.y, c.z - a.z};
    // Match the CPU's separate products on nearly collinear edges.
    const float3 n{__fsub_rn(u.y * v.z, u.z * v.y), __fsub_rn(u.z * v.x, u.x * v.z),
                   __fsub_rn(u.x * v.y, u.y * v.x)};
    const float length = sqrtf(__fadd_rn(__fadd_rn(n.x * n.x, n.y * n.y), n.z * n.z));
    if (!(length > 0.0f)) return 0;
    return encodeNormal(n.x / length) | (encodeNormal(n.y / length) << 8) | (encodeNormal(n.z / length) << 16);
}

__device__ ScreenVertex toScreen(float4 p, int width, int height)
{
    return {static_cast<int>(roundf(clamp01(0.5f * (p.x / p.w + 1.0f)) * width * SUBPIXEL)),
            static_cast<int>(roundf(clamp01(0.5f * (p.y / p.w + 1.0f)) * height * SUBPIXEL)),
            clamp01(p.z / p.w)};
}

__device__ int firstRow(int y)
{
    return (y + HALF_PIXEL - 1) >> SUBPIXEL_BITS;
}

struct Triangle {
    int2 a, b, c;
    float z, dzdx, dzdy;
    uint32_t color;
};

__device__ Triangle makeTriangle(ScreenVertex a, ScreenVertex b, ScreenVertex c, int64_t area, uint32_t color)
{
    const float dzdx = __fsub_rn((b.z - a.z) * (c.y - a.y), (c.z - a.z) * (b.y - a.y)) / float(area);
    const float dzdy = __fsub_rn((b.x - a.x) * (c.z - a.z), (c.x - a.x) * (b.z - a.z)) / float(area);
    return {{a.x, a.y}, {b.x, b.y}, {c.x, c.y}, a.z, dzdx, dzdy, color};
}

struct Slice {
    Triangle tri;
    int index, count;
};

constexpr int SLICE_CAPACITY = 1 << 17;

struct Counts {
    unsigned long long slices;
    unsigned wide, thin, large;
};

struct Queues {
    Counts *counts;
    Triangle *wide, *thin;
    unsigned *large;
    Slice *slices;
};

__device__ int64_t signedArea(ScreenVertex a, ScreenVertex b, ScreenVertex c)
{
    return int64_t(b.x - a.x) * (c.y - a.y) - int64_t(b.y - a.y) * (c.x - a.x);
}

__device__ unsigned outcode(float4 p)
{
    return (p.z < 0) | ((p.z > p.w) << 1) | ((p.x < -p.w) << 2) |
           ((p.x > p.w) << 3) | ((p.y < -p.w) << 4) | ((p.y > p.w) << 5);
}

template<int Threads, int LanesX = 1>
__device__ void draw(Triangle t, int width, uint64_t *framebuffer, int index = 0, int count = 1);

__global__ void setup(const float *vertices, const unsigned *faces, ProjectionGPU projection,
                      unsigned nfaces, int width, int height, Queues q, uint64_t *framebuffer)
{
    const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= nfaces) return;
    const uint3 face = loadFace(faces, id);
    const float3 v0 = loadVertex(vertices, face.x);
    const float3 v1 = loadVertex(vertices, face.y);
    const float3 v2 = loadVertex(vertices, face.z);
    const float4 p0 = project(projection, v0), p1 = project(projection, v1), p2 = project(projection, v2);
    const unsigned m0 = outcode(p0), m1 = outcode(p1), m2 = outcode(p2);
    if (m0 & m1 & m2) return;
    if (m0 | m1 | m2) {
        q.large[atomicAdd(&q.counts->large, 1u)] = id;
        return;
    }

    const auto a = toScreen(p0, width, height), b = toScreen(p1, width, height), c = toScreen(p2, width, height);
    const int w = firstRow(max(a.x, max(b.x, c.x))) - firstRow(min(a.x, min(b.x, c.x)));
    const int h = firstRow(max(a.y, max(b.y, c.y))) - firstRow(min(a.y, min(b.y, c.y)));
    const int64_t area = signedArea(a, b, c);
    if (!w || !h || !area) return;
    const auto magnitude = llabs(area);
    // Scheduling thresholds only affect the amount of parallelism, not coverage.
    if (magnitude > 384 * PIXEL_AREA || w > 256 || h > 512) {
        q.large[atomicAdd(&q.counts->large, 1u)] = id;
        return;
    }
    const Triangle tri = makeTriangle(a, b, c, area, shadeFragment(v0, v1, v2));
    // Avoid a queue round trip for tiny faces. For the rest, estimate the mean span
    // length by area / rows: a large bounding box can hide a very thin triangle.
    if (w <= 48 && h <= 48 && magnitude <= 128 * PIXEL_AREA) {
        draw<1>(tri, width, framebuffer);
    } else if (magnitude > 4 * h * PIXEL_AREA) {
        q.wide[atomicAdd(&q.counts->wide, 1u)] = tri;
    } else {
        q.thin[-int(atomicAdd(&q.counts->thin, 1u))] = tri;
    }
}

// Find ceil((x_intersection - HALF_PIXEL) / SUBPIXEL). Round to a nearby
// pixel first, then use an integer edge test to correct the rounding. Unlike
// taking ceil of the float directly, this also handles exact shared-edge ties.
__device__ int crossing(int2 a, int2 b, int y)
{
    const int dx = b.x - a.x, dy = b.y - a.y;
    const float x = fmaf(__fdividef(float(y - a.y), float(dy)), float(dx), float(a.x - HALF_PIXEL));
    const int i = __float2int_rn(x / SUBPIXEL);
    const int64_t r = int64_t(a.x - HALF_PIXEL - i * SUBPIXEL) * dy + int64_t(y - a.y) * dx;
    return i + (dy > 0 ? r > 0 : r < 0);
}

// Each group covers a triangle. Its rows are independent, unlike Bresenham's
// incremental error term. Multiple lanes walk a span for the largest triangles.
template<int Threads, int LanesX>
__device__ void draw(Triangle t, int width, uint64_t *framebuffer, int index, int count)
{
    const auto a = t.a, b = t.b, c = t.c;
    const int first = firstRow(min(a.y, min(b.y, c.y)));
    const int end = firstRow(max(a.y, max(b.y, c.y)));
    const int lane = threadIdx.x % Threads;
    constexpr int rows = Threads / LanesX;
    for (int y = first + lane / LanesX + index * rows; y < end; y += count * rows) {
        const int py = y * SUBPIXEL + HALF_PIXEL;
        // Exactly one vertex is on the other side of this scanline from the other two.
        const bool ab = (a.y <= py) == (b.y <= py), ac = (a.y <= py) == (c.y <= py);
        const auto pivot = ab ? c : ac ? b : a;
        const int x0 = crossing(pivot, ab || ac ? a : b, py);
        const int x1 = crossing(pivot, ab ? b : c, py);
        const float row_depth = fmaf(t.dzdy, float(py - a.y), t.z);
        for (int x = min(x0, x1) + lane % LanesX; x < max(x0, x1); x += LanesX) {
            const float depth = clamp01(fmaf(t.dzdx, float(x * SUBPIXEL + HALF_PIXEL - a.x), row_depth));
            const auto fragment = (static_cast<unsigned long long>(__float_as_uint(depth)) << 32) | t.color;
            auto *pixel = reinterpret_cast<unsigned long long *>(&framebuffer[size_t(y) * width + x]);
            // Large spans run last and often fail the depth test. Keys only decrease,
            // so even a stale atomic load can safely reject a losing fragment.
            if constexpr (Threads == BLOCK) {
                cuda::atomic_ref<unsigned long long, cuda::thread_scope_device> value(*pixel);
                if (value.load(cuda::memory_order_relaxed) <= fragment) continue;
            }
            atomicMin(pixel, fragment);
        }
    }
}

__global__ void rasterizeWarps(Queues q, int width, uint64_t *framebuffer)
{
    const unsigned wide = q.counts->wide;
    const unsigned n = wide + q.counts->thin;
    for (unsigned i = (blockIdx.x * blockDim.x + threadIdx.x) / 32; i < n; i += gridDim.x * blockDim.x / 32) {
        if (i < wide) draw<32, 4>(q.wide[i], width, framebuffer);
        else draw<32>(q.thin[-int(i - wide)], width, framebuffer);
    }
}

__device__ float planeDistance(float4 p, int plane)
{
    switch (plane) {
        case 0: return p.z;         // near
        case 1: return p.w - p.z;   // far
        case 2: return p.w + p.x;   // left
        case 3: return p.w - p.x;   // right
        case 4: return p.w + p.y;   // top
        default: return p.w - p.y;  // bottom
    }
}

__device__ float4 clipIntersection(float4 a, float4 b, float da, float db)
{
    // Interpolate from the inside endpoint, so shared edges clip identically.
    if (da < 0.0f) {
        const auto tmp = a; a = b; b = tmp;
        const float d = da; da = db; db = d;
    }
    const float t = da / (da - db);
    return {fmaf(t, b.x - a.x, a.x), fmaf(t, b.y - a.y, a.y),
            fmaf(t, b.z - a.z, a.z), fmaf(t, b.w - a.w, a.w)};
}

__device__ int clip(float4 a, float4 b, float4 c, int width, int height, ScreenVertex *output)
{
    const unsigned clip_mask = outcode(a) | outcode(b) | outcode(c);
    if (!clip_mask) {
        output[0] = toScreen(a, width, height);
        output[1] = toScreen(b, width, height);
        output[2] = toScreen(c, width, height);
        return 3;
    }
    // Sutherland–Hodgman clipping: each plane adds at most one vertex.
    float4 polygons[2][9] = {{a, b, c}};
    int input = 0, size = 3;
    for (int plane = 0; plane < 6; ++plane) {
        if (!(clip_mask & (1u << plane))) continue;
        int count = 0;
        float4 prev = polygons[input][size - 1];
        float dp = planeDistance(prev, plane);
        for (int i = 0; i < size; ++i) {
            const float4 curr = polygons[input][i];
            const float dc = planeDistance(curr, plane);
            if ((dp < 0.0f && dc > 0.0f) || (dp > 0.0f && dc < 0.0f)) {
                polygons[1 - input][count++] = clipIntersection(prev, curr, dp, dc);
            }
            if (dc >= 0.0f) polygons[1 - input][count++] = curr;
            prev = curr;
            dp = dc;
        }
        if (count < 3) return 0;
        size = count;
        input = 1 - input;
    }
    for (int i = 0; i < size; ++i) output[i] = toScreen(polygons[input][i], width, height);
    return size;
}

__global__ void prepareLarge(const float *vertices, const unsigned *faces, ProjectionGPU projection,
                             int width, int height, Queues q, uint64_t *framebuffer)
{
    const unsigned n = q.counts->large;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const uint3 face = loadFace(faces, q.large[i]);
        const float3 a = loadVertex(vertices, face.x);
        const float3 b = loadVertex(vertices, face.y);
        const float3 c = loadVertex(vertices, face.z);
        const auto color = shadeFragment(a, b, c);
        ScreenVertex polygon[9];
        const int size = clip(project(projection, a), project(projection, b), project(projection, c), width, height, polygon);
        for (int j = 2; j < size; ++j) {
            const auto area = signedArea(polygon[0], polygon[j - 1], polygon[j]);
            if (!area) continue;
            const auto tri = makeTriangle(polygon[0], polygon[j - 1], polygon[j], area, color);
            // Stripe large faces over several blocks, targeting ~2K fragments per block.
            int count = 1 + int(min(llabs(area) / (2048 * PIXEL_AREA), 31LL));
            const auto start = atomicAdd(&q.counts->slices, static_cast<unsigned long long>(count));
            if (start >= SLICE_CAPACITY) {
                // Bounded scratch even if every input face clips into multiple triangles.
                draw<1>(tri, width, framebuffer);
                continue;
            }
            count = min(count, SLICE_CAPACITY - int(start));
            for (int k = 0; k < count; ++k) q.slices[start + k] = {tri, k, count};
        }
    }
}

__global__ void rasterizeLarge(Queues q, int width, uint64_t *framebuffer)
{
    const unsigned n = min(q.counts->slices, static_cast<unsigned long long>(SLICE_CAPACITY));
    for (unsigned i = blockIdx.x; i < n; i += gridDim.x) {
        const Slice s = q.slices[i];
        draw<BLOCK, 16>(s.tri, width, framebuffer, s.index, s.count);
    }
}

} // namespace

namespace cuda {

void sw_rasterize_normals(const gpu::WorkSize &work_size, const gpu::gpu_mem_32f &vertices,
    const gpu::gpu_mem_32u &faces, const gpu::gpu_mem_64u &framebuffer,
    const ProjectionGPU &projection, unsigned int nfaces, int width, int height)
{
    if (!nfaces) return;
    gpu::Context context;
    cudaStream_t stream = context.cudaStream();
    // Reuse storage, not geometry: rebuild all queues on the device every frame.
    // Wide and thin lists grow from opposite ends; one face can enter only one list.
    auto &pool = context.memoryPool();
    auto *counts = pool.allocateN<Counts>("raster.counts", 1).cuptr();
    auto *tri = pool.allocateN<Triangle>("raster.triangles", nfaces).cuptr();
    auto *ids = pool.allocateN<unsigned>("raster.ids", nfaces).cuptr();
    auto *slices = pool.allocateN<Slice>("raster.slices", SLICE_CAPACITY).cuptr();
    Queues q{counts, tri, tri + nfaces - 1, ids, slices};
    CUDA_SAFE_CALL(cudaMemsetAsync(counts, 0, sizeof(Counts), stream));
    setup<<<work_size.cuGridSize(), work_size.cuBlockSize(), 0, stream>>>(
        vertices.cuptr(), faces.cuptr(), projection, nfaces, width, height, q, framebuffer.cuptr());
    CUDA_CHECK_KERNEL_ASYNC(stream);
    const unsigned blocks = ::std::min((nfaces - 1) / (BLOCK / 32) + 1, 32768u);
    rasterizeWarps<<<blocks, BLOCK, 0, stream>>>(q, width, framebuffer.cuptr());
    CUDA_CHECK_KERNEL_ASYNC(stream);
    prepareLarge<<<1024, BLOCK, 0, stream>>>(vertices.cuptr(), faces.cuptr(), projection,
                                             width, height, q, framebuffer.cuptr());
    CUDA_CHECK_KERNEL_ASYNC(stream);
    rasterizeLarge<<<16384, BLOCK, 0, stream>>>(q, width, framebuffer.cuptr());
    CUDA_CHECK_KERNEL(stream);
}

} // namespace cuda
