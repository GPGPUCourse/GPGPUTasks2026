#ifdef __CLION_IDE__
#include <libgpu/opencl/cl/clion_defines.cl>
#endif

#pragma OPENCL FP_CONTRACT OFF

#include "../shared_structs/projection_gpu_shared.h"
#include "mesh_helpers.cl"
#include "../defines.h"

#define SUBPIXEL 256
#define HALF_PIXEL (SUBPIXEL / 2)

typedef struct {
    int x, y;
    float z;
} ScreenVertex;

typedef struct {
    int first, end;
    bool left;
    int x, step;
    long error, stepError, divisor;
} EdgeWalker;

static inline float projectRow(const float *row, float3 p)
{
    return fma(row[0], p.x, fma(row[1], p.y, fma(row[2], p.z, row[3])));
}

static inline float4 project(ProjectionGPU projection, float3 p)
{
    return (float4)(projectRow(projection.rows[0], p), projectRow(projection.rows[1], p),
                    projectRow(projection.rows[2], p), projectRow(projection.rows[3], p));
}

static inline ScreenVertex toScreen(float4 p, int width, int height)
{
    return (ScreenVertex){(int)round(clamp(0.5f * (p.x / p.w + 1.0f), 0.0f, 1.0f) * width * SUBPIXEL),
                          (int)round(clamp(0.5f * (p.y / p.w + 1.0f), 0.0f, 1.0f) * height * SUBPIXEL),
                          clamp(p.z / p.w, 0.0f, 1.0f)};
}

static inline int firstRow(int y)
{
    return (y - HALF_PIXEL + SUBPIXEL - 1) / SUBPIXEL;
}

static inline int floorQuotient(long n, long d, long *remainder)
{
    int q = (int)(n / d);
    *remainder = n % d;
    if (*remainder < 0) { --q; *remainder += d; }
    return q;
}

static inline long edge(int2 a, int2 b, int2 p)
{
    return ((long)b.x - a.x) * ((long)p.y - a.y) - ((long)b.y - a.y) * ((long)p.x - a.x);
}

static inline bool insideEdge(int2 a, int2 b, int2 p)
{
    const long value = edge(a, b, p);
    const bool top_left = b.y < a.y || (b.y == a.y && b.x > a.x);
    return value > 0 || (value == 0 && top_left);
}

static inline bool coversPixel(int2 a, int2 b, int2 c, int2 p)
{
    const long area = edge(a, b, c);
    if (area == 0) {
        return false;
    }
    if (area < 0) {
        const int2 temp = b;
        b = c;
        c = temp;
    }
    return insideEdge(a, b, p) && insideEdge(b, c, p) && insideEdge(c, a, p);
}

static inline float depthAtPixel(ScreenVertex a, ScreenVertex b, ScreenVertex c, int2 pixel_center)
{
    long area = edge((int2)(a.x, a.y), (int2)(b.x, b.y), (int2)(c.x, c.y));
    if (area < 0) {
        const ScreenVertex temp = b;
        b = c;
        c = temp;
        area = -area;
    }

    const float dzdx = ((b.z - a.z) * (c.y - a.y) - (c.z - a.z) * (b.y - a.y)) / (float)area;
    const float dzdy = ((b.x - a.x) * (c.z - a.z) - (c.x - a.x) * (b.z - a.z)) / (float)area;
    const float row_depth = fma(dzdy, (float)(pixel_center.y - a.y), a.z);
    const float depth = fma(dzdx, (float)(pixel_center.x - a.x), row_depth);
    return depth > 0.0f ? fmin(1.0f, depth) : 0.0f;
}

// Bresenham: represent the intersection as a quotient and a remainder, then
// advance one row with an integer step and an error carry.
static inline EdgeWalker makeEdgeWalker(ScreenVertex a, ScreenVertex b)
{
    EdgeWalker edge;
    edge.left = a.y > b.y;
    if (edge.left) { ScreenVertex tmp = a; a = b; b = tmp; }
    edge.first = firstRow(a.y);
    edge.end = firstRow(b.y);
    if (edge.first == edge.end) return edge;
    const long dx = b.x - a.x, dy = b.y - a.y;
    edge.divisor = dy * SUBPIXEL;
    const long n = (a.x - HALF_PIXEL) * dy + dx * (edge.first * SUBPIXEL + HALF_PIXEL - a.y);
    edge.x = floorQuotient(n, edge.divisor, &edge.error);
    edge.step = floorQuotient(dx * SUBPIXEL, edge.divisor, &edge.stepError);
    return edge;
}

static inline uint shadeFragment(float3 v0, float3 v1, float3 v2)
{
    const float3 n = cross(v1 - v0, v2 - v0);
    const float len = sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
    if (!(len > 0.0f)) return 0;
    const uint3 c = convert_uint3(round(255.0f * clamp(0.5f * (n / len) + 0.5f, 0.0f, 1.0f)));
    return c.x | (c.y << 8) | (c.z << 16);
}

static inline void binScreenTriangle(ScreenVertex a, ScreenVertex b, ScreenVertex c,
                                     int width, int height, uint face_id,
                                     __global uint *tile_counts,
                                     __global const ulong *tile_offsets,
                                     __global uint *triangle_ids)
{
    int min_x = min(min(a.x, b.x), c.x);
    int max_x = max(max(a.x, b.x), c.x);
    int min_y = min(min(a.y, b.y), c.y);
    int max_y = max(max(a.y, b.y), c.y);

    int tiles_x = (width + 7) / 8;
    int first_tile_x = min_x / (8 * SUBPIXEL);
    int last_tile_x = min(max_x / (8 * SUBPIXEL), tiles_x - 1);

    int tiles_y = (height + 7) / 8;
    int first_tile_y = min_y / (8 * SUBPIXEL);
    int last_tile_y = min(max_y / (8 * SUBPIXEL), tiles_y - 1);

    long area = (long)(b.x - a.x) * (c.y - a.y) - (long)(b.y - a.y) * (c.x - a.x);
    if (area == 0) return;

    for (int tile_y = first_tile_y; tile_y <= last_tile_y; ++tile_y) {
        for (int tile_x = first_tile_x; tile_x <= last_tile_x; ++tile_x) {
            int tile_id = tile_y * tiles_x + tile_x;
            uint slot = atomic_inc(&tile_counts[tile_id]);
            if (triangle_ids) {
                triangle_ids[tile_offsets[tile_id] + slot] = face_id;
            }
        }
    }
}

static inline float planeDistance(float4 p, int plane)
{
    switch (plane) {
        case 0: return p.z;
        case 1: return p.w - p.z;
        case 2: return p.w + p.x;
        case 3: return p.w - p.x;
        case 4: return p.w + p.y;
        default: return p.w - p.y;
    }
}

static inline float4 clipIntersection(float4 a, float4 b, float da, float db)
{
    if (da < 0.0f) {
        float4 tmp = a; a = b; b = tmp;
        float d = da; da = db; db = d;
    }
    return fma((float4)(da / (da - db)), b - a, a);
}

static inline int clipTriangle(float4 a, float4 b, float4 c, __private float4 *polygon)
{
    uint clip_mask = 0;
    for (int plane = 0; plane < 6; ++plane) {
        const bool ca = planeDistance(a, plane) < 0.0f;
        const bool cb = planeDistance(b, plane) < 0.0f;
        const bool cc = planeDistance(c, plane) < 0.0f;
        if (ca && cb && cc) return 0;
        if (ca || cb || cc) clip_mask |= 1u << plane;
    }

    polygon[0] = a;
    polygon[1] = b;
    polygon[2] = c;
    if (!clip_mask) return 3;

    // Homogeneous Sutherland–Hodgman clipping.
    float4 scratch[9];
    __private float4 *input = polygon;
    __private float4 *output = scratch;
    int size = 3;
    for (int plane = 0; plane < 6; ++plane) {
        if (!(clip_mask & (1u << plane))) continue;
        int count = 0;
        float4 prev = input[size - 1];
        float dp = planeDistance(prev, plane);
        for (int i = 0; i < size; ++i) {
            const float4 curr = input[i];
            const float dc = planeDistance(curr, plane);
            if ((dp < 0.0f && dc > 0.0f) || (dp > 0.0f && dc < 0.0f)) {
                output[count++] = clipIntersection(prev, curr, dp, dc);
            }
            if (dc >= 0.0f) output[count++] = curr;
            prev = curr;
            dp = dc;
        }
        if (count < 3) return 0;
        size = count;
        __private float4 *temp = input;
        input = output;
        output = temp;
    }

    if (input != polygon) {
        for (int i = 0; i < size; ++i) {
            polygon[i] = input[i];
        }
    }
    return size;
}

static inline void binTriangle(float4 a, float4 b, float4 c, int width, int height,
                               uint face_id, __global uint *tile_counts,
                               __global const ulong *tile_offsets, __global uint *triangle_ids)
{
    float4 polygon[9];
    const int size = clipTriangle(a, b, c, polygon);
    if (size == 0) return;

    const ScreenVertex first = toScreen(polygon[0], width, height);
    ScreenVertex prev = toScreen(polygon[1], width, height);
    for (int i = 2; i < size; ++i) {
        const ScreenVertex curr = toScreen(polygon[i], width, height);
        binScreenTriangle(first, prev, curr, width, height, face_id,
                          tile_counts, tile_offsets, triangle_ids);
        prev = curr;
    }
}

static inline void binFace(__global const float *vertices, __global const uint *faces,
                           ProjectionGPU projection, uint nfaces, int width, int height,
                           __global uint *tile_counts, __global const ulong *tile_offsets,
                           __global uint *triangle_ids)
{
    const uint thread_id = get_global_id(0);
    if (thread_id >= nfaces) {
        return;
    }
    const uint face_id = thread_id;
    const uint3 face = loadFace(faces, face_id);
    const float3 v0 = loadVertex(vertices, face.x);
    const float3 v1 = loadVertex(vertices, face.y);
    const float3 v2 = loadVertex(vertices, face.z);
    binTriangle(project(projection, v0), project(projection, v1), project(projection, v2),
                width, height, face_id, tile_counts, tile_offsets, triangle_ids);
}

__kernel void sw_rasterize_normals(__global const float *vertices, __global const uint *faces,
                                  ProjectionGPU projection, uint nfaces, int width, int height,
                                  __global uint *tile_counts)
{
    binFace(vertices, faces, projection, nfaces, width, height, tile_counts, 0, 0);
}

static inline ulong scanTileBlock(ulong value, __local ulong *prefixes)
{
    const size_t lane = get_local_id(0);
    prefixes[lane] = value;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint stride = 1; stride < GROUP_SIZE; stride *= 2) {
        const ulong delta = lane >= stride ? prefixes[lane - stride] : 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        value += delta;
        prefixes[lane] = value;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    return value;
}

__attribute__((reqd_work_group_size(GROUP_SIZE, 1, 1)))
__kernel void scan_tile_counts(__global const uint *tile_counts, __global ulong *tile_offsets,
                              __global ulong *block_sums, ulong count)
{
    const size_t i = get_global_id(0);
    __local ulong prefixes[GROUP_SIZE];
    const ulong prefix = scanTileBlock(i < count ? tile_counts[i] : 0, prefixes);
    if (i == 0) tile_offsets[0] = 0;
    if (i < count) tile_offsets[i + 1] = prefix;
    if (get_local_id(0) == GROUP_SIZE - 1) block_sums[get_group_id(0)] = prefix;
}

__attribute__((reqd_work_group_size(GROUP_SIZE, 1, 1)))
__kernel void scan_tile_block_sums(__global ulong *sums, __global ulong *block_sums, ulong count)
{
    const size_t i = get_global_id(0);
    __local ulong prefixes[GROUP_SIZE];
    const ulong prefix = scanTileBlock(i < count ? sums[i] : 0, prefixes);
    if (i < count) sums[i] = prefix;
    if (get_local_id(0) == GROUP_SIZE - 1) block_sums[get_group_id(0)] = prefix;
}

__attribute__((reqd_work_group_size(GROUP_SIZE, 1, 1)))
__kernel void add_tile_block_offsets(__global ulong *prefixes, __global const ulong *block_prefixes,
                                     ulong count, uint shift)
{
    const size_t i = get_global_id(0);
    const size_t block_id = get_group_id(0);
    if (i < count && block_id > 0) {
        prefixes[i + shift] += block_prefixes[block_id - 1];
    }
}

__kernel void fill_tile_lists(__global const float *vertices, __global const uint *faces,
                             ProjectionGPU projection, uint nfaces, int width, int height,
                             __global uint *tile_counts, __global const ulong *tile_offsets,
                             __global uint *triangle_ids)
{
    binFace(vertices, faces, projection, nfaces, width, height, tile_counts, tile_offsets, triangle_ids);
}

__kernel void rasterize_tiles(__global const float *vertices, __global const uint *faces,
                              ProjectionGPU projection, int width, int height,
                              __global const ulong *tile_offsets, __global const uint *triangle_ids,
                              __global ulong *framebuffer)
{
    const size_t x = get_global_id(0);
    const size_t y = get_global_id(1);
    if (x >= (size_t)width || y >= (size_t)height) {
        return;
    }

    const size_t tile_id = get_group_id(1) * ((width + 7) / 8) + get_group_id(0);
    const ulong begin = tile_offsets[tile_id];
    const ulong end = tile_offsets[tile_id + 1];
    const int2 pixel_center = (int2)(x * SUBPIXEL + HALF_PIXEL, y * SUBPIXEL + HALF_PIXEL);

    ulong best = ~(ulong)0;
    for (ulong i = begin; i < end; ++i) {
        const uint3 face = loadFace(faces, triangle_ids[i]);
        const float3 v0 = loadVertex(vertices, face.x);
        const float3 v1 = loadVertex(vertices, face.y);
        const float3 v2 = loadVertex(vertices, face.z);

        float4 polygon[9];
        const int size = clipTriangle(project(projection, v0), project(projection, v1),
                                      project(projection, v2), polygon);
        if (size == 0) continue;

        const ScreenVertex first = toScreen(polygon[0], width, height);
        ScreenVertex prev = toScreen(polygon[1], width, height);
        const int2 a = (int2)(first.x, first.y);
        for (int j = 2; j < size; ++j) {
            const ScreenVertex curr = toScreen(polygon[j], width, height);
            const int2 b = (int2)(prev.x, prev.y);
            const int2 c = (int2)(curr.x, curr.y);
            if (coversPixel(a, b, c, pixel_center)) {
                const float depth = depthAtPixel(first, prev, curr, pixel_center);
                const ulong key = ((ulong)as_uint(depth) << 32) | shadeFragment(v0, v1, v2);
                best = min(best, key);
            }
            prev = curr;
        }
    }

    framebuffer[y * width + x] = best;
}
