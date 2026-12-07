#include <cuda_runtime.h>

#include <libgpu/context.h>
#include <libgpu/cuda/utils.h>
#include <libgpu/device_memory_pool.h>

#include <cub/device/device_scan.cuh>

#include <algorithm>
#include <climits>
#include <cstdint>

#include "../kernels.h"
#include "mesh_helpers.cu"

namespace {

constexpr int SUBPIXEL_BITS = 8;
constexpr int SUBPIXEL = 1 << SUBPIXEL_BITS;
constexpr int HALF_PIXEL = SUBPIXEL / 2;
// Laine and Karras: the coarse pass divides each 128x128 bin into 8x8 tiles.
constexpr int TILE_SIZE = 8;
constexpr int BIN_SIZE = 128;
constexpr int BIN_CAPACITY = 4096;
constexpr int DIRECT_PIXELS = 512;
constexpr int SETUP_THREADS = 128;
constexpr int CLIP_PLANE_COUNT = 6;
constexpr int MAX_CLIPPED_VERTICES = 3 + CLIP_PLANE_COUNT;
constexpr unsigned int MAX_STORED_TRIANGLES = 1u << 20;
constexpr unsigned int MAX_TILE_REFERENCES = 1u << 24;
static_assert(BIN_SIZE % TILE_SIZE == 0);

using Fragment = unsigned long long;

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

__device__ uint32_t normalColor(float3 a, float3 b, float3 c)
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

__device__ int firstSample(int coord)
{
    return (coord + HALF_PIXEL - 1) / SUBPIXEL;
}

struct Rect {
    int left, top, right, bottom; // Right and bottom are exclusive.

    __device__ bool empty() const { return left >= right || top >= bottom; }

    __device__ int64_t pixelCount() const { return int64_t(right - left) * (bottom - top); }

    __device__ Rect intersect(Rect other) const
    {
        return {max(left, other.left), max(top, other.top),
                min(right, other.right), min(bottom, other.bottom)};
    }

    __device__ Rect coveringCells(int size) const
    {
        return {left / size, top / size, (right - 1) / size + 1, (bottom - 1) / size + 1};
    }

    __device__ static Rect fromCell(int x, int y, int size)
    {
        const int left = x * size, top = y * size;
        return {left, top, left + size, top + size};
    }
};

struct Triangle {
    int2 a, b, c;
    float z, dzdx, dzdy;
    uint32_t color;

    __device__ Rect bounds() const
    {
        const int min_x = min(a.x, min(b.x, c.x));
        const int min_y = min(a.y, min(b.y, c.y));
        const int max_x = max(a.x, max(b.x, c.x));
        const int max_y = max(a.y, max(b.y, c.y));
        return {firstSample(min_x), firstSample(min_y), firstSample(max_x), firstSample(max_y)};
    }

    __device__ Fragment fragment(int x, int y) const
    {
        const float row_depth = fmaf(dzdy, float(y * SUBPIXEL + HALF_PIXEL - a.y), z);
        const float depth = clamp01(fmaf(dzdx, float(x * SUBPIXEL + HALF_PIXEL - a.x), row_depth));
        return (Fragment{__float_as_uint(depth)} << 32) | color;
    }
};

struct Edge {
    int step_x, step_y;
    int64_t offset;

    __device__ static Edge from(int2 a, int2 b)
    {
        const int step_x = a.y - b.y, step_y = b.x - a.x;
        // Fold the sample center and the top-left fill rule into the edge equation.
        const int exclude = step_x < 0 || (step_x == 0 && step_y < 0);
        const int64_t center = int64_t(step_x) * (HALF_PIXEL - a.x) + int64_t(step_y) * (HALF_PIXEL - a.y);
        return {step_x, step_y, (center - exclude) >> SUBPIXEL_BITS};
    }

    __device__ int64_t at(int x, int y) const { return offset + int64_t(step_x) * x + int64_t(step_y) * y; }

    __device__ bool overlaps(Rect rect) const
    {
        return at(step_x < 0 ? rect.left : rect.right - 1, step_y < 0 ? rect.top : rect.bottom - 1) >= 0;
    }
};

struct Coverage {
    Edge ab, bc, ca;

    __device__ static Coverage from(const Triangle &tri)
    {
        return {Edge::from(tri.a, tri.b), Edge::from(tri.b, tri.c), Edge::from(tri.c, tri.a)};
    }

    __device__ bool mayCover(Rect rect) const
    {
        return ab.overlaps(rect) && bc.overlaps(rect) && ca.overlaps(rect);
    }

    __device__ bool covers(int x, int y) const
    {
        return (ab.at(x, y) | bc.at(x, y) | ca.at(x, y)) >= 0;
    }
};

__device__ bool setupTriangle(ScreenVertex a, ScreenVertex b, ScreenVertex c,
                              Triangle &tri, Rect &bounds, Coverage &coverage)
{
    tri.a = {a.x, a.y};
    tri.b = {b.x, b.y};
    tri.c = {c.x, c.y};
    bounds = tri.bounds();
    if (bounds.empty()) return false;
    int64_t area = int64_t(b.x - a.x) * (c.y - a.y) - int64_t(b.y - a.y) * (c.x - a.x);
    if (area == 0) return false;
    if (area < 0) {
        const auto tmp = b;
        b = c;
        c = tmp;
        tri.b = {b.x, b.y};
        tri.c = {c.x, c.y};
        area = -area;
    }
    coverage = Coverage::from(tri);
    if (!coverage.mayCover(bounds)) return false;
    tri.z = a.z;
    tri.dzdx = ((b.z - a.z) * (c.y - a.y) - (c.z - a.z) * (b.y - a.y)) / float(area);
    tri.dzdy = ((b.x - a.x) * (c.z - a.z) - (c.x - a.x) * (b.z - a.z)) / float(area);
    return true;
}

struct BinQueues {
    unsigned int *counts, *entries;
    int columns, capacity;

    __device__ unsigned int *entriesFor(unsigned int index) const { return entries + size_t(index) * capacity; }

    __device__ unsigned int size(unsigned int index) const { return min(counts[index], unsigned(capacity)); }

    __device__ bool push(unsigned int index, unsigned int id) const
    {
        const unsigned int entry = atomicAdd(&counts[index], 1u);
        if (entry >= unsigned(capacity)) return false;
        entriesFor(index)[entry] = id;
        return true;
    }
};

struct TileQueues {
    unsigned int *counts, *offsets, *entries;
    int columns, shards;
    unsigned int capacity;

    __device__ bool push(unsigned int queue, unsigned int id) const
    {
        // The count pass reserved exactly one slot for each visit.
        const unsigned int slot = atomicSub(&counts[queue], 1u) - 1u;
        const unsigned int position = offsets[queue] + slot;
        if (position >= capacity) return false;
        entries[position] = id;
        return true;
    }
};

struct BoundedSum {
    unsigned int capacity;

    // Queues after the shared buffer fills receive empty ranges.
    __host__ __device__ unsigned int operator()(unsigned int a, unsigned int b) const
    {
        return min(a + b, capacity);
    }
};

struct RasterTarget {
    BinQueues bins;
    TileQueues tiles;
    Triangle *triangles;
    unsigned int *triangle_counts;
    Fragment *framebuffer;
    int width, height, bin_shards;
    unsigned int triangles_per_shard;
};

__device__ void rasterizeAtomic(const RasterTarget &target, const Triangle &tri, const Coverage &coverage, Rect rect)
{
    for (int y = rect.top; y < rect.bottom; ++y) {
        int64_t ab = coverage.ab.at(rect.left, y);
        int64_t bc = coverage.bc.at(rect.left, y);
        int64_t ca = coverage.ca.at(rect.left, y);
        for (int x = rect.left; x < rect.right; ++x) {
            if ((ab | bc | ca) >= 0) {
                atomicMin(&target.framebuffer[size_t(y) * target.width + x], tri.fragment(x, y));
            }
            ab += coverage.ab.step_x;
            bc += coverage.bc.step_x;
            ca += coverage.ca.step_x;
        }
    }
}

__device__ void binTriangle(const RasterTarget &target, const Triangle &tri, const Coverage &coverage,
                            Rect bounds)
{
    // For small bounds, direct writes cost less than building and reading tile lists.
    if (bounds.pixelCount() <= DIRECT_PIXELS) {
        rasterizeAtomic(target, tri, coverage, bounds);
        return;
    }
    // Independent queues let blocks append to the same bin with less contention.
    const unsigned int shard = blockIdx.x % target.bin_shards;
    const unsigned int slot = atomicAdd(&target.triangle_counts[shard], 1u);
    // shortcut: the triangle store is bounded, use direct writes for excess triangles.
    if (slot >= target.triangles_per_shard) {
        rasterizeAtomic(target, tri, coverage, bounds);
        return;
    }
    const unsigned int id = shard * target.triangles_per_shard + slot;
    target.triangles[id] = tri;
    const Rect bins = bounds.coveringCells(BIN_SIZE);
    for (int y = bins.top; y < bins.bottom; ++y) {
        for (int x = bins.left; x < bins.right; ++x) {
            const Rect rect = bounds.intersect(Rect::fromCell(x, y, BIN_SIZE));
            const unsigned int queue = (y * target.bins.columns + x) * target.bin_shards + shard;
            // shortcut: bounded queues use atomic writes on overflow, grow them if overflow is frequent.
            if (coverage.mayCover(rect) && !target.bins.push(queue, id)) {
                rasterizeAtomic(target, tri, coverage, rect);
            }
        }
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

__device__ unsigned int clipCode(float4 p)
{
    unsigned int code = 0;
    #pragma unroll
    for (int plane = 0; plane < CLIP_PLANE_COUNT; ++plane) {
        code |= unsigned(planeDistance(p, plane) < 0.0f) << plane;
    }
    return code;
}

struct alignas(16) ProjectedVertex {
    ScreenVertex screen;
    unsigned int clip_code;
};

__global__ void projectVertices(const float *vertices, ProjectionGPU projection, unsigned int nvertices,
                                int width, int height, ProjectedVertex *projected)
{
    const unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= nvertices) return;
    const float4 p = project(projection, loadVertex(vertices, id));
    const unsigned int clip_code = clipCode(p);
    projected[id] = {clip_code ? ScreenVertex{} : toScreen(p, width, height), clip_code};
}

__device__ __noinline__ void clipAndBin(float3 v0, float3 v1, float3 v2, const ProjectionGPU &projection,
                                       unsigned int clip_mask, const RasterTarget &target)
{
    // Sutherland–Hodgman clipping: each plane adds at most one vertex.
    float4 polygons[2][MAX_CLIPPED_VERTICES] = {{project(projection, v0), project(projection, v1), project(projection, v2)}};
    int input = 0, size = 3;
    for (int plane = 0; plane < CLIP_PLANE_COUNT; ++plane) {
        if (!(clip_mask & (1u << plane))) continue;
        const auto *polygon = polygons[input];
        auto *clipped = polygons[1 - input];
        int count = 0;
        float4 prev = polygon[size - 1];
        float dp = planeDistance(prev, plane);
        for (int i = 0; i < size; ++i) {
            const float4 curr = polygon[i];
            const float dc = planeDistance(curr, plane);
            if ((dp < 0.0f && dc > 0.0f) || (dp > 0.0f && dc < 0.0f)) {
                clipped[count++] = clipIntersection(prev, curr, dp, dc);
            }
            if (dc >= 0.0f) clipped[count++] = curr;
            prev = curr;
            dp = dc;
        }
        if (count < 3) return;
        size = count;
        input = 1 - input;
    }

    const uint32_t color = normalColor(v0, v1, v2);
    const auto *polygon = polygons[input];
    const ScreenVertex first = toScreen(polygon[0], target.width, target.height);
    ScreenVertex prev = toScreen(polygon[1], target.width, target.height);
    for (int i = 2; i < size; ++i) {
        const ScreenVertex curr = toScreen(polygon[i], target.width, target.height);
        Triangle tri;
        Rect bounds;
        Coverage coverage;
        if (setupTriangle(first, prev, curr, tri, bounds, coverage)) {
            tri.color = color;
            binTriangle(target, tri, coverage, bounds);
        }
        prev = curr;
    }
}

__global__ void setupAndBin(const float *vertices, const unsigned int *faces, const ProjectedVertex *projected,
                            ProjectionGPU projection, unsigned int nfaces, RasterTarget target)
{
    const unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= nfaces) return;
    const uint3 face = loadFace(faces, id);
    const ProjectedVertex a = projected[face.x], b = projected[face.y], c = projected[face.z];
    if (a.clip_code & b.clip_code & c.clip_code) return;
    const unsigned int clip_mask = a.clip_code | b.clip_code | c.clip_code;
    if (clip_mask) {
        clipAndBin(loadVertex(vertices, face.x), loadVertex(vertices, face.y), loadVertex(vertices, face.z),
                   projection, clip_mask, target);
        return;
    }

    Triangle tri;
    Rect bounds;
    Coverage coverage;
    if (!setupTriangle(a.screen, b.screen, c.screen, tri, bounds, coverage)) return;
    tri.color = normalColor(loadVertex(vertices, face.x), loadVertex(vertices, face.y), loadVertex(vertices, face.z));
    binTriangle(target, tri, coverage, bounds);
}

enum class TilePass { Count, Write };

template<TilePass Pass>
__global__ void coarseRasterize(RasterTarget target)
{
    const unsigned int bin = blockIdx.x / target.bin_shards;
    const unsigned int tile_shard = (blockIdx.x % target.bin_shards) % target.tiles.shards;
    const Rect bin_rect = Rect::fromCell(bin % target.bins.columns, bin / target.bins.columns, BIN_SIZE);
    const unsigned int count = target.bins.size(blockIdx.x);
    const auto *entries = target.bins.entriesFor(blockIdx.x);
    constexpr int threads_per_triangle = 2;
    const int lane = threadIdx.x % threads_per_triangle;
    for (unsigned int i = threadIdx.x / threads_per_triangle; i < count; i += blockDim.x / threads_per_triangle) {
        const unsigned int id = entries[i];
        const Triangle tri = target.triangles[id];
        const Rect bounds = tri.bounds().intersect(bin_rect);
        const Rect tiles = bounds.coveringCells(TILE_SIZE);
        const Coverage coverage = Coverage::from(tri);
        for (int y = tiles.top; y < tiles.bottom; ++y) {
            for (int x = tiles.left + lane; x < tiles.right; x += threads_per_triangle) {
                const Rect rect = bounds.intersect(Rect::fromCell(x, y, TILE_SIZE));
                if (!coverage.mayCover(rect)) continue;
                const unsigned int queue = (y * target.tiles.columns + x) * target.tiles.shards + tile_shard;
                if constexpr (Pass == TilePass::Count) {
                    atomicAdd(&target.tiles.counts[queue], 1u);
                } else if (!target.tiles.push(queue, id)) {
                    // shortcut: the shared tile buffer has a memory limit, draw excess references directly.
                    rasterizeAtomic(target, tri, coverage, rect);
                }
            }
        }
    }
}

__global__ void fineRasterize(RasterTarget target)
{
    const unsigned int first_shard = blockIdx.x * target.tiles.shards;
    const unsigned int first = target.tiles.offsets[first_shard];
    const unsigned int count = target.tiles.offsets[first_shard + target.tiles.shards] - first;
    if (!count) return;
    const auto *entries = target.tiles.entries + first;
    const int x = (blockIdx.x % target.tiles.columns) * TILE_SIZE + threadIdx.x % TILE_SIZE;
    const int y = (blockIdx.x / target.tiles.columns) * TILE_SIZE + threadIdx.x / TILE_SIZE;
    const bool in_frame = x < target.width && y < target.height;
    const size_t pixel = size_t(y) * target.width + x;

    constexpr unsigned int batch_size = 16;
    struct Prepared {
        Triangle triangle;
        Coverage coverage;
    };
    __shared__ Prepared batch[batch_size];
    // The packed (depth, RGB) minimum is independent of the order of the queues.
    Fragment best = in_frame ? target.framebuffer[pixel] : ~Fragment{0};
    for (unsigned int start = 0; start < count; start += batch_size) {
        const unsigned int batch_count = min(batch_size, count - start);
        if (threadIdx.x < batch_count) {
            const Triangle tri = target.triangles[entries[start + threadIdx.x]];
            batch[threadIdx.x] = {tri, Coverage::from(tri)};
        }
        __syncthreads();
        if (in_frame) {
            for (unsigned int i = 0; i < batch_count; ++i) {
                const Fragment candidate = batch[i].triangle.fragment(x, y);
                if (candidate < best && batch[i].coverage.covers(x, y)) {
                    best = candidate;
                }
            }
        }
        __syncthreads();
    }
    if (in_frame) target.framebuffer[pixel] = best;
}

} // namespace

namespace cuda {

void sw_rasterize_normals(const gpu::WorkSize &work_size, const gpu::gpu_mem_32f &vertices,
    const gpu::gpu_mem_32u &faces, const gpu::gpu_mem_64u &framebuffer,
    const ProjectionGPU &projection, unsigned int nfaces, int width, int height)
{
    if (!nfaces) return;
    rassert(width > 0 && height > 0 && width <= INT_MAX / SUBPIXEL && height <= INT_MAX / SUBPIXEL, 72143601);
    const unsigned int nvertices = narrow_cast<unsigned int>(vertices.number() / 3);
    const int bin_shards = ::std::min(32u, div_ceil(nfaces, 32768u));
    const auto triangle_capacity = ::std::min(size_t(nfaces) * (MAX_CLIPPED_VERTICES - 2), size_t(MAX_STORED_TRIANGLES));
    const auto triangles_per_shard = narrow_cast<unsigned int>(div_ceil(triangle_capacity, size_t(bin_shards)));
    const int bin_columns = div_ceil(width, BIN_SIZE);
    const int tile_columns = div_ceil(width, TILE_SIZE);
    const size_t bin_queue_count = size_t(bin_columns) * div_ceil(height, BIN_SIZE) * bin_shards;
    const size_t tile_count = size_t(tile_columns) * div_ceil(height, TILE_SIZE);
    const size_t bin_counter_count = bin_queue_count + bin_shards;
    const int tile_shards = ::std::min(bin_shards, 4);
    const int tile_counter_count = narrow_cast<int>(tile_count * tile_shards + 1);
    const auto tile_capacity = narrow_cast<unsigned int>(
        ::std::min(size_t(MAX_TILE_REFERENCES), ::std::max(size_t(nfaces), 4 * tile_count)));

    gpu::Context context;
    auto &pool = context.memoryPool();
    const auto projected_buffer = pool.allocate("sw_rasterize_normals.projected", size_t(nvertices) * sizeof(ProjectedVertex));
    const auto triangle_buffer = pool.allocate("sw_rasterize_normals.triangles",
                                               size_t(triangles_per_shard) * bin_shards * sizeof(Triangle));
    const auto bin_buffer = pool.allocateN<unsigned int>("sw_rasterize_normals.bins",
                                                        bin_queue_count * BIN_CAPACITY + bin_counter_count);
    const auto tile_buffer = pool.allocateN<unsigned int>("sw_rasterize_normals.tiles",
                                                         2 * size_t(tile_counter_count) + tile_capacity);
    auto *bin_counts = bin_buffer.cuptr();
    auto *tile_counts = tile_buffer.cuptr();
    auto *tile_offsets = tile_counts + tile_counter_count;
    const BinQueues bins{bin_counts, bin_counts + bin_counter_count, bin_columns, BIN_CAPACITY};
    const TileQueues tiles{tile_counts, tile_offsets, tile_offsets + tile_counter_count,
                           tile_columns, tile_shards, tile_capacity};
    const RasterTarget target{bins, tiles, static_cast<Triangle*>(triangle_buffer.cuptr()), bin_counts + bin_queue_count,
                              reinterpret_cast<Fragment*>(framebuffer.cuptr()), width, height, bin_shards, triangles_per_shard};
    auto *projected = static_cast<ProjectedVertex*>(projected_buffer.cuptr());
    const auto stream = context.cudaStream();
    const BoundedSum tile_sum{tile_capacity};
    size_t scan_bytes = 0;
    const auto scan_tile_counts = [&](void *scratch) {
        return cub::DeviceScan::ExclusiveScan(scratch, scan_bytes, tile_counts, tile_offsets,
                                              tile_sum, 0u, tile_counter_count, stream);
    };
    CUDA_SAFE_CALL(scan_tile_counts(nullptr));
    const auto scan_buffer = pool.allocate("sw_rasterize_normals.scan", scan_bytes);

    CUDA_SAFE_CALL(cudaMemsetAsync(bin_counts, 0, bin_counter_count * sizeof(unsigned int), stream));
    CUDA_SAFE_CALL(cudaMemsetAsync(tile_counts, 0, size_t(tile_counter_count) * sizeof(unsigned int), stream));

    projectVertices<<<div_ceil(nvertices, unsigned(SETUP_THREADS)), SETUP_THREADS, 0, stream>>>(
        vertices.cuptr(), projection, nvertices, width, height, projected);
    CUDA_CHECK_KERNEL_ASYNC(stream);
    setupAndBin<<<work_size.cuGridSize(), work_size.cuBlockSize(), 0, stream>>>(
        vertices.cuptr(), faces.cuptr(), projected, projection, nfaces, target);
    CUDA_CHECK_KERNEL_ASYNC(stream);
    coarseRasterize<TilePass::Count><<<bin_queue_count, SETUP_THREADS, 0, stream>>>(target);
    CUDA_CHECK_KERNEL_ASYNC(stream);
    CUDA_SAFE_CALL(scan_tile_counts(scan_buffer.cuptr()));
    coarseRasterize<TilePass::Write><<<bin_queue_count, SETUP_THREADS, 0, stream>>>(target);
    CUDA_CHECK_KERNEL_ASYNC(stream);
    fineRasterize<<<tile_count, TILE_SIZE * TILE_SIZE, 0, stream>>>(target);
    CUDA_CHECK_KERNEL(stream);
}

} // namespace cuda
