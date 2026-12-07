#include <cuda_runtime.h>

#include <libgpu/context.h>
#include <libgpu/cuda/utils.h>
#include <libgpu/device_memory_pool.h>

#include <cstdint>

#include "../kernels.h"
#include "../defines.h"
#include "mesh_helpers.cu"

namespace {

constexpr int SUBPIXEL = 256;
constexpr int HALF_PIXEL = SUBPIXEL / 2;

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
    const float3 n{u.y * v.z - u.z * v.y, u.z * v.x - u.x * v.z, u.x * v.y - u.y * v.x};
    const float length = sqrtf(n.x * n.x + n.y * n.y + n.z * n.z);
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
    return (y - HALF_PIXEL + SUBPIXEL - 1) / SUBPIXEL;
}

constexpr int TILE_SIZE = 8;
constexpr int SMALL_TRIANGLE_PIXELS = 16;
constexpr unsigned int MAX_SUBTRIANGLES = 7;

struct ScreenTriangle {
    ScreenVertex a, b, c;
    float dzdx, dzdy;
    uint32_t color;
    int left, top, right, bottom;
};

__device__ bool insideEdge(ScreenVertex a, ScreenVertex b, int x, int y)
{
    const int dx = b.x - a.x, dy = b.y - a.y;
    const int64_t edge = int64_t(dx) * (y - a.y) - int64_t(dy) * (x - a.x);
    return edge > 0 || (edge == 0 && (dy < 0 || (dy == 0 && dx > 0)));
}

__device__ uint64_t shadePixel(const ScreenTriangle &triangle, int x, int y, uint64_t best)
{
    const int px = x * SUBPIXEL + HALF_PIXEL;
    const int py = y * SUBPIXEL + HALF_PIXEL;
    const float row_depth = fmaf(triangle.dzdy, float(py - triangle.a.y), triangle.a.z);
    const float depth = clamp01(fmaf(triangle.dzdx, float(px - triangle.a.x), row_depth));
    // Nonnegative float bits sort as integers. Update depth and RGB together.
    const uint64_t fragment = (uint64_t(__float_as_uint(depth)) << 32) | triangle.color;
    if (fragment < best && insideEdge(triangle.a, triangle.b, px, py) &&
        insideEdge(triangle.b, triangle.c, px, py) && insideEdge(triangle.c, triangle.a, px, py)) {
        best = fragment;
    }
    return best;
}

__device__ void emitTriangle(ScreenVertex a, ScreenVertex b, ScreenVertex c, int width, int height,
    uint32_t color, uint64_t *framebuffer, ScreenTriangle *triangles,
    unsigned int face_id, unsigned int nfaces, unsigned int &queued_count)
{
    int64_t area = int64_t(b.x - a.x) * (c.y - a.y) - int64_t(b.y - a.y) * (c.x - a.x);
    if (area == 0) return;
    if (area < 0) { const auto tmp = b; b = c; c = tmp; area = -area; }
    ScreenTriangle triangle;
    triangle.a = a; triangle.b = b; triangle.c = c;
    triangle.left = max(0, firstRow(min(a.x, min(b.x, c.x))));
    triangle.right = min(width, firstRow(max(a.x, max(b.x, c.x))));
    triangle.top = max(0, firstRow(min(a.y, min(b.y, c.y))));
    triangle.bottom = min(height, firstRow(max(a.y, max(b.y, c.y))));
    if (triangle.left >= triangle.right || triangle.top >= triangle.bottom) return;
    triangle.dzdx = ((b.z - a.z) * (c.y - a.y) - (c.z - a.z) * (b.y - a.y)) / float(area);
    triangle.dzdy = ((b.x - a.x) * (c.z - a.z) - (c.x - a.x) * (b.z - a.z)) / float(area);
    triangle.color = color;
    if (size_t(triangle.right - triangle.left) * (triangle.bottom - triangle.top) <= SMALL_TRIANGLE_PIXELS) {
        for (int y = triangle.top; y < triangle.bottom; ++y) {
            for (int x = triangle.left; x < triangle.right; ++x) {
                const uint64_t fragment = shadePixel(triangle, x, y, ~uint64_t{0});
                if (fragment != ~uint64_t{0}) {
                    atomicMin(reinterpret_cast<unsigned long long*>(&framebuffer[size_t(y) * width + x]), fragment);
                }
            }
        }
        return;
    }
    triangles[size_t(queued_count++) * nfaces + face_id] = triangle;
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

__device__ __noinline__ void clipAndPrepare(float4 a, float4 b, float4 c, unsigned int clip_mask,
    int width, int height, uint32_t color, uint64_t *framebuffer, ScreenTriangle *triangles,
    unsigned int face_id, unsigned int nfaces, unsigned int &queued_count)
{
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
        if (count < 3) return;
        size = count;
        input = 1 - input;
    }

    const auto *polygon = polygons[input];
    const ScreenVertex first = toScreen(polygon[0], width, height);
    for (int i = 2; i < size; ++i) {
        emitTriangle(first, toScreen(polygon[i - 1], width, height), toScreen(polygon[i], width, height),
                                width, height, color, framebuffer, triangles, face_id, nfaces, queued_count);
    }
}

__global__ void prepare_triangles(const float *vertices, const unsigned int *faces,
    uint64_t *framebuffer, ProjectionGPU projection, unsigned int nfaces, int width, int height,
    ScreenTriangle *triangles, uint8_t *triangle_counts)
{
    const unsigned int face_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (face_id >= nfaces) return;
    triangle_counts[face_id] = 0;
    const uint3 face = loadFace(faces, face_id);
    const float3 v0 = loadVertex(vertices, face.x);
    const float3 v1 = loadVertex(vertices, face.y);
    const float3 v2 = loadVertex(vertices, face.z);
    const float4 p0 = project(projection, v0);
    const float4 p1 = project(projection, v1);
    const float4 p2 = project(projection, v2);
    unsigned int clip_mask = 0;
    for (int plane = 0; plane < 6; ++plane) {
        const bool c0 = planeDistance(p0, plane) < 0.0f;
        const bool c1 = planeDistance(p1, plane) < 0.0f;
        const bool c2 = planeDistance(p2, plane) < 0.0f;
        if (c0 && c1 && c2) return;
        if (c0 || c1 || c2) clip_mask |= 1u << plane;
    }
    // A flat normal is the same for every fragment of this triangle.
    const uint32_t color = shadeFragment(v0, v1, v2);
    unsigned int queued_count = 0;
    if (clip_mask) {
        clipAndPrepare(p0, p1, p2, clip_mask, width, height, color, framebuffer,
                       triangles, face_id, nfaces, queued_count);
    } else {
        emitTriangle(toScreen(p0, width, height), toScreen(p1, width, height), toScreen(p2, width, height),
                     width, height, color, framebuffer, triangles, face_id, nfaces, queued_count);
    }
    triangle_counts[face_id] = queued_count;
}

__device__ void extendSpan(ScreenVertex a, ScreenVertex b, int y, int &left, int &right)
{
    if (a.y > b.y) { const auto tmp = a; a = b; b = tmp; }
    if (a.y == b.y || y < a.y || y > b.y) return;
    const int64_t dy = b.y - a.y, dx = b.x - a.x;
    const int x = int((int64_t(a.x) * dy + dx * (y - a.y)) / dy);
    left = min(left, x);
    right = max(right, x + 1);
}

__device__ void tileSpan(const ScreenTriangle &triangle, int tile_y, int &first, int &end)
{
    const int y0 = tile_y * TILE_SIZE * SUBPIXEL + HALF_PIXEL;
    const int y1 = (tile_y * TILE_SIZE + TILE_SIZE - 1) * SUBPIXEL + HALF_PIXEL;
    int left = 2147483647, right = 0;
    const ScreenVertex vertices[] = {triangle.a, triangle.b, triangle.c};
    for (int v = 0; v < 3; ++v) {
        if (vertices[v].y >= y0 && vertices[v].y <= y1) {
            left = min(left, vertices[v].x);
            right = max(right, vertices[v].x);
        }
        const ScreenVertex a = vertices[v], b = vertices[(v + 1) % 3];
        extendSpan(a, b, y0, left, right);
        extendSpan(a, b, y1, left, right);
    }
    if (left > right) { first = end = 0; return; }
    const int left_pixel = max(triangle.left, firstRow(left));
    const int right_pixel = min(triangle.right, firstRow(right) + 1);
    first = left_pixel / TILE_SIZE;
    end = (right_pixel + TILE_SIZE - 1) / TILE_SIZE;
}

template<bool WRITE>
__global__ void bin_triangles(const ScreenTriangle *triangles, const uint8_t *triangle_counts,
    unsigned int nfaces, int tiles_x, uint64_t *counts, const uint64_t *prefixes, uint64_t *references)
{
    const unsigned int face_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (face_id >= nfaces) return;
    for (unsigned int subtriangle = 0; subtriangle < triangle_counts[face_id]; ++subtriangle) {
        const uint64_t triangle_id = uint64_t(subtriangle) * nfaces + face_id;
        const ScreenTriangle triangle = triangles[triangle_id];
        for (int tile_y = triangle.top / TILE_SIZE; tile_y <= (triangle.bottom - 1) / TILE_SIZE; ++tile_y) {
            int first = 0, end = 0;
            tileSpan(triangle, tile_y, first, end);
            for (int tile_x = first; tile_x < end; ++tile_x) {
                const unsigned int tile = tile_y * tiles_x + tile_x;
                const uint64_t offset = atomicAdd(reinterpret_cast<unsigned long long*>(&counts[tile]), 1ull);
                if (WRITE) {
                    const uint64_t start = tile == 0 ? 0 : prefixes[tile - 1];
                    references[start + offset] = triangle_id;
                }
            }
        }
    }
}

__device__ uint64_t warpScan(uint64_t value)
{
    const unsigned int lane = threadIdx.x % 32;
    for (unsigned int offset = 1; offset < 32; offset *= 2) {
        const uint64_t left = __shfl_up_sync(0xffffffff, value, offset);
        if (lane >= offset) value += left;
    }
    return value;
}

__global__ void scan_counts(uint64_t *prefixes, uint64_t *block_sums, size_t n)
{
    __shared__ uint64_t warp_sums[GROUP_SIZE / 32];
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int lane = threadIdx.x % 32;
    const unsigned int warp = threadIdx.x / 32;
    const uint64_t value = warpScan(i < n ? prefixes[i] : 0);
    if (lane == 31) warp_sums[warp] = value;
    __syncthreads();
    if (warp == 0) {
        const uint64_t sum = warpScan(lane < GROUP_SIZE / 32 ? warp_sums[lane] : 0);
        if (lane < GROUP_SIZE / 32) warp_sums[lane] = sum;
    }
    __syncthreads();
    if (i < n) prefixes[i] = value + (warp == 0 ? 0 : warp_sums[warp - 1]);
    if (block_sums && threadIdx.x == 0) block_sums[blockIdx.x] = warp_sums[GROUP_SIZE / 32 - 1];
}

__global__ void add_offsets(uint64_t *prefixes, const uint64_t *block_prefixes, size_t n)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && blockIdx.x != 0) prefixes[i] += block_prefixes[blockIdx.x - 1];
}

__global__ void rasterize_tiles(const ScreenTriangle *triangles, const uint64_t *prefixes,
    const uint64_t *references, size_t ntiles, int tiles_x, int width, int height, uint64_t *framebuffer)
{
    const unsigned int thread = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int tile = thread / 32;
    if (tile >= ntiles) return;
    const unsigned int lane = threadIdx.x % 32;
    const int x = (tile % tiles_x) * TILE_SIZE + lane % TILE_SIZE;
    const int y = (tile / tiles_x) * TILE_SIZE + lane / TILE_SIZE;
    const bool valid0 = x < width && y < height;
    const bool valid1 = x < width && y + 4 < height;
    uint64_t best0 = valid0 ? framebuffer[size_t(y) * width + x] : ~uint64_t{0};
    uint64_t best1 = valid1 ? framebuffer[size_t(y + 4) * width + x] : ~uint64_t{0};
    const uint64_t start = tile == 0 ? 0 : prefixes[tile - 1];
    const uint64_t end = prefixes[tile];
    for (uint64_t i = start; i < end; ++i) {
        const ScreenTriangle triangle = triangles[references[i]];
        if (valid0) best0 = shadePixel(triangle, x, y, best0);
        if (valid1) best1 = shadePixel(triangle, x, y + 4, best1);
    }
    if (valid0) framebuffer[size_t(y) * width + x] = best0;
    if (valid1) framebuffer[size_t(y + 4) * width + x] = best1;
}

} // namespace

namespace cuda {

void sw_rasterize_normals(const gpu::WorkSize &work_size, const gpu::gpu_mem_32f &vertices,
    const gpu::gpu_mem_32u &faces, const gpu::gpu_mem_64u &framebuffer,
    const ProjectionGPU &projection, unsigned int nfaces, int width, int height)
{
    if (nfaces == 0 || width <= 0 || height <= 0) return;
    gpu::Context context;
    cudaStream_t stream = context.cudaStream();
    auto &pool = context.memoryPool();
    auto triangles = pool.allocateN<ScreenTriangle>("raster_triangles", size_t(nfaces) * MAX_SUBTRIANGLES);
    auto triangle_counts = pool.allocateN<uint8_t>("raster_triangle_counts", nfaces);
    const int tiles_x = div_ceil(width, TILE_SIZE), tiles_y = div_ceil(height, TILE_SIZE);
    const size_t ntiles = size_t(tiles_x) * tiles_y;
    std::vector<gpu::gpu_mem_64u> levels;
    std::vector<size_t> sizes;
    size_t count = ntiles;
    for (size_t level = 0; ; ++level) {
        sizes.push_back(count);
        levels.push_back(pool.allocateN<uint64_t>("raster_prefix_" + std::to_string(level), count));
        if (count <= GROUP_SIZE) break;
        count = div_ceil(count, size_t(GROUP_SIZE));
    }

    ::prepare_triangles<<<work_size.cuGridSize(), work_size.cuBlockSize(), 0, stream>>>(
        vertices.cuptr(), faces.cuptr(), framebuffer.cuptr(), projection, nfaces, width, height,
        triangles.cuptr(), triangle_counts.cuptr());
    CUDA_CHECK_KERNEL_ASYNC(stream);
    CUDA_SAFE_CALL(cudaMemsetAsync(levels.front().cuptr(), 0, ntiles * sizeof(uint64_t), stream));
    ::bin_triangles<false><<<work_size.cuGridSize(), work_size.cuBlockSize(), 0, stream>>>(
        triangles.cuptr(), triangle_counts.cuptr(), nfaces, tiles_x, levels.front().cuptr(), nullptr, nullptr);
    CUDA_CHECK_KERNEL_ASYNC(stream);
    for (size_t level = 0; level < levels.size(); ++level) {
        const gpu::WorkSize work(GROUP_SIZE, sizes[level]);
        uint64_t *block_sums = level + 1 < levels.size() ? levels[level + 1].cuptr() : nullptr;
        ::scan_counts<<<work.cuGridSize(), work.cuBlockSize(), 0, stream>>>(
            levels[level].cuptr(), block_sums, sizes[level]);
        CUDA_CHECK_KERNEL_ASYNC(stream);
    }
    for (size_t level = levels.size() - 1; level > 0; --level) {
        const gpu::WorkSize work(GROUP_SIZE, sizes[level - 1]);
        ::add_offsets<<<work.cuGridSize(), work.cuBlockSize(), 0, stream>>>(
            levels[level - 1].cuptr(), levels[level].cuptr(), sizes[level - 1]);
        CUDA_CHECK_KERNEL_ASYNC(stream);
    }
    CUDA_CHECK_KERNEL_SYNC(stream);
    uint64_t reference_count = 0;
    levels.front().readN(&reference_count, 1, ntiles - 1);
    if (reference_count == 0) return;

    auto references = pool.allocateN<uint64_t>("raster_references", reference_count);
    auto cursors = pool.allocateN<uint64_t>("raster_cursors", ntiles);
    CUDA_SAFE_CALL(cudaMemsetAsync(cursors.cuptr(), 0, ntiles * sizeof(uint64_t), stream));
    ::bin_triangles<true><<<work_size.cuGridSize(), work_size.cuBlockSize(), 0, stream>>>(
        triangles.cuptr(), triangle_counts.cuptr(), nfaces, tiles_x, cursors.cuptr(),
        levels.front().cuptr(), references.cuptr());
    CUDA_CHECK_KERNEL_ASYNC(stream);
    const gpu::WorkSize work(GROUP_SIZE, ntiles * 32);
    ::rasterize_tiles<<<work.cuGridSize(), work.cuBlockSize(), 0, stream>>>(
        triangles.cuptr(), levels.front().cuptr(), references.cuptr(), ntiles, tiles_x,
        width, height, framebuffer.cuptr());
    CUDA_CHECK_KERNEL(stream);
}

} // namespace cuda