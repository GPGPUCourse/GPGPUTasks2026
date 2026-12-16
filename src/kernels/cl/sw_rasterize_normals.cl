#ifdef __CLION_IDE__
#include <libgpu/opencl/cl/clion_defines.cl>
#endif

#if defined(SW_USE_ATOMIC_MIN)
#pragma OPENCL EXTENSION cl_khr_int64_extended_atomics : enable
#else
#pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable
#endif
#pragma OPENCL FP_CONTRACT OFF

#include "../defines.h"
#include "../shared_structs/projection_gpu_shared.h"
#include "mesh_helpers.cl"

#define SUBPIXEL 256
#define HALF_PIXEL (SUBPIXEL / 2)
#define SMALL_SAMPLES 16
#define MAX_SERIAL_SAMPLES 32768
#define SPAN_COLUMNS 16

typedef struct {
    int x, y;
    float z;
} ScreenVertex;


typedef struct {
    ScreenVertex a, b, c;
    float dzdx, dzdy;
} ScreenTriangle;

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


static inline uint shadeFragment(float3 v0, float3 v1, float3 v2)
{
    const float3 n = cross(v1 - v0, v2 - v0);
    const float len = sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
    if (!(len > 0.0f)) return 0;
    const uint3 c = convert_uint3(round(255.0f * clamp(0.5f * (n / len) + 0.5f, 0.0f, 1.0f)));
    return c.x | (c.y << 8) | (c.z << 16);
}


static inline void writeFragment(volatile __global ulong *pixel, float depth, uint color)
{
    const ulong key = ((ulong)as_uint(depth > 0.0f ? min(1.0f, depth) : 0.0f) << 32) | color;
#if defined(SW_USE_ATOMIC_MIN)
    atom_min(pixel, key);
#else
    const ulong empty = ~(ulong)0;
    ulong previous = atom_cmpxchg(pixel, empty, key);
    while (previous != empty && key < previous) {
        const ulong observed = atom_cmpxchg(pixel, previous, key);
        if (observed == previous) break;
        previous = observed;
    }
#endif
}

static inline uint outcode(float4 p)
{
    return (uint)(p.z < 0.0f) | ((uint)(p.w - p.z < 0.0f) << 1) |
           ((uint)(p.w + p.x < 0.0f) << 2) | ((uint)(p.w - p.x < 0.0f) << 3) |
           ((uint)(p.w + p.y < 0.0f) << 4) | ((uint)(p.w - p.y < 0.0f) << 5);
}

static inline int4 projectVertex(ProjectionGPU projection, float3 vertex, int width, int height)
{
    const float4 clip = project(projection, vertex);
    const uint mask = outcode(clip);
    if (mask) return (int4)(0, 0, 0, mask);
    const ScreenVertex screen = toScreen(clip, width, height);
    return (int4)(screen.x, screen.y, as_int(screen.z), 0);
}

static inline ScreenVertex unpackScreen(int4 vertex)
{
    return (ScreenVertex){vertex.x, vertex.y, as_float(vertex.z)};
}

static inline ScreenTriangle depthPlane(ScreenVertex a, ScreenVertex b, ScreenVertex c, float area)
{
    const float dzdx = ((b.z - a.z) * (c.y - a.y) - (c.z - a.z) * (b.y - a.y)) / area;
    const float dzdy = ((b.x - a.x) * (c.z - a.z) - (c.x - a.x) * (b.z - a.z)) / area;
    return (ScreenTriangle){a, b, c, dzdx, dzdy};
}

static inline bool covers(ScreenVertex a, ScreenVertex b, int x, int y)
{
    const int dx = b.x - a.x, dy = b.y - a.y;
    const int edge = dx * (y - a.y) - dy * (x - a.x);
    return edge > 0 || (edge == 0 && (dy < 0 || (dy == 0 && dx > 0)));
}

static inline int ceilQuotient(long n, long d)
{
    // Correct the floating-point estimate to the exact integer ceiling.
    int q = convert_int_rtz((float)n / (float)d);
    long residual = n - (long)q * d;
    while (residual > 0) { ++q; residual -= d; }
    while (residual <= -d) { --q; residual += d; }
    return q;
}

typedef struct {
    int first, end, x, step;
    long error, remainder, divisor;
    bool left;
} SpanEdge;

static inline SpanEdge makeSpanEdge(ScreenVertex a, ScreenVertex b)
{
    SpanEdge edge;
    edge.left = a.y > b.y;
    if (edge.left) { const ScreenVertex tmp = a; a = b; b = tmp; }
    edge.first = firstRow(a.y);
    edge.end = firstRow(b.y);
    if (edge.first == edge.end) return edge;
    const long dx = b.x - a.x, dy = b.y - a.y;
    const long n = (a.x - HALF_PIXEL) * dy + dx * (edge.first * SUBPIXEL + HALF_PIXEL - a.y);
    edge.divisor = dy * SUBPIXEL;
    edge.x = ceilQuotient(n, edge.divisor);
    edge.error = edge.x * edge.divisor - n;
    edge.step = -ceilQuotient(-dx, dy);
    edge.remainder = (dx - edge.step * dy) * SUBPIXEL;
    return edge;
}

static inline void drawMedium(ScreenTriangle t, int width, uint color, __global ulong *framebuffer)
{
    SpanEdge edges[3] = {makeSpanEdge(t.a, t.b), makeSpanEdge(t.b, t.c), makeSpanEdge(t.c, t.a)};
    const int first = firstRow(min(t.a.y, min(t.b.y, t.c.y)));
    const int end = firstRow(max(t.a.y, max(t.b.y, t.c.y)));
    for (int y = first; y < end; ++y) {
        int left = 0, right = width;
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            SpanEdge *edge = &edges[i];
            if (y < edge->first || y >= edge->end) continue;
            if (edge->left) left = max(0, edge->x);
            else right = min(width, edge->x);
            edge->x += edge->step;
            edge->error -= edge->remainder;
            if (edge->error < 0) { ++edge->x; edge->error += edge->divisor; }
        }
        const float row_depth = fma(t.dzdy, (float)(y * SUBPIXEL + HALF_PIXEL - t.a.y), t.a.z);
        for (int x = left; x < right; ++x) {
            const float depth = fma(t.dzdx, (float)(x * SUBPIXEL + HALF_PIXEL - t.a.x), row_depth);
            writeFragment(framebuffer + (size_t)y * width + x, depth, color);
        }
    }
}

static inline void enqueueFace(__global uint *deferred, volatile __global uint *deferred_count, uint face_id)
{
    // Each face enters the queue at most once, so it fits in nfaces entries.
    deferred[atomic_inc(deferred_count)] = face_id;
}

__kernel void sw_clear_deferred(__global uint *deferred_count)
{
    *deferred_count = 0;
}

__kernel void sw_rasterize_normals(__global const float *vertices, __global const uint *faces,
                                   __global ulong *framebuffer, __global uint *deferred,
                                   volatile __global uint *deferred_count, ProjectionGPU projection, uint nfaces, int width, int height)
{
    const uint face_id = get_global_id(0);
    if (face_id >= nfaces) return;
    const uint3 face = loadFace(faces, face_id);
    const int4 p = projectVertex(projection, loadVertex(vertices, face.x), width, height);
    const int4 q = projectVertex(projection, loadVertex(vertices, face.y), width, height);
    const int4 r = projectVertex(projection, loadVertex(vertices, face.z), width, height);
    if (p.w & q.w & r.w) return;
    if (p.w | q.w | r.w) {
        enqueueFace(deferred, deferred_count, face_id);
        return;
    }

    ScreenVertex a = unpackScreen(p), b = unpackScreen(q), c = unpackScreen(r);
    const int min_x = min(a.x, min(b.x, c.x)), max_x = max(a.x, max(b.x, c.x));
    const int min_y = min(a.y, min(b.y, c.y)), max_y = max(a.y, max(b.y, c.y));
    // Rasterization covers half-open spans. No sample at max_x or max_y is inside.
    const int first_x = firstRow(min_x), end_x = firstRow(max_x);
    const int first_y = firstRow(min_y), end_y = firstRow(max_y);
    const int columns = end_x - first_x, rows = end_y - first_y;
    if (!columns || !rows) return;
    if ((long)columns * rows > MAX_SERIAL_SAMPLES) {
        enqueueFace(deferred, deferred_count, face_id);
        return;
    }

    if (max_x - min_x > 8192 || max_y - min_y > 8192 || columns * rows > SMALL_SAMPLES) {
        long area = (long)(b.x - a.x) * (c.y - a.y) - (long)(b.y - a.y) * (c.x - a.x);
        if (!area) return;
        if (area < 0) { const ScreenVertex tmp = b; b = c; c = tmp; area = -area; }
        const uint color = shadeFragment(loadVertex(vertices, face.x), loadVertex(vertices, face.y), loadVertex(vertices, face.z));
        drawMedium(depthPlane(a, b, c, (float)area), width, color, framebuffer);
        return;
    }

    // Differences from an in-bounds sample are at most 8192 subpixels per axis.
    // Even the difference between two products fits in signed 32 bits.
    int area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    if (!area) return;
    if (area < 0) { const ScreenVertex tmp = b; b = c; c = tmp; area = -area; }
    uint coverage = 0;
    for (int y = first_y; y < end_y; ++y) {
        for (int x = first_x; x < end_x; ++x) {
            const int sx = x * SUBPIXEL + HALF_PIXEL, sy = y * SUBPIXEL + HALF_PIXEL;
            if (covers(a, b, sx, sy) && covers(b, c, sx, sy) && covers(c, a, sx, sy))
                coverage |= 1u << ((y - first_y) * columns + x - first_x);
        }
    }
    if (!coverage) return;

    const ScreenTriangle tri = depthPlane(a, b, c, (float)area);
    const uint color = shadeFragment(loadVertex(vertices, face.x), loadVertex(vertices, face.y), loadVertex(vertices, face.z));
    while (coverage) {
        const uint bit = 31u - clz(coverage);
        coverage ^= 1u << bit;
        const int x = first_x + (int)bit % columns, y = first_y + (int)bit / columns;
        const float row_depth = fma(tri.dzdy, (float)(y * SUBPIXEL + HALF_PIXEL - a.y), a.z);
        const float depth = fma(tri.dzdx, (float)(x * SUBPIXEL + HALF_PIXEL - a.x), row_depth);
        writeFragment(framebuffer + (size_t)y * width + x, depth, color);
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


static inline int clipTriangle(float4 a, float4 b, float4 c, uint clip_mask, int width, int height, ScreenVertex *screen)
{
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
            if ((dp < 0.0f && dc > 0.0f) || (dp > 0.0f && dc < 0.0f))
                polygons[1 - input][count++] = clipIntersection(prev, curr, dp, dc);
            if (dc >= 0.0f) polygons[1 - input][count++] = curr;
            prev = curr;
            dp = dc;
        }
        if (count < 3) return 0;
        size = count;
        input = 1 - input;
    }
    for (int i = 0; i < size; ++i)
        screen[i] = toScreen(polygons[input][i], width, height);
    return size;
}

static inline void intersectRow(ScreenVertex a, ScreenVertex b, int sample_y, __local int *left, __local int *right)
{
    const bool is_left = a.y > b.y;
    if (is_left) { const ScreenVertex tmp = a; a = b; b = tmp; }
    if (sample_y < a.y || sample_y >= b.y) return;
    const long dx = b.x - a.x, dy = b.y - a.y;
    const long n = (a.x - HALF_PIXEL) * dy + dx * (sample_y - a.y);
    const int crossing = ceilQuotient(n, dy * SUBPIXEL);
    if (is_left) *left = max(0, crossing);
    else *right = min(*right, crossing);
}

__attribute__((reqd_work_group_size(SW_SPAN_GROUP_SIZE, 1, 1)))
__kernel void sw_rasterize_spans(__global const float *vertices, __global const uint *faces,
                                 __global ulong *framebuffer, __global const uint *deferred, __global const uint *deferred_count,
                                 ProjectionGPU projection, int width, int height)
{
    const uint lane = get_local_id(0);
    const int column = lane % SPAN_COLUMNS, row = lane / SPAN_COLUMNS;
    const int rows_per_group = get_local_size(0) / SPAN_COLUMNS;
    __local ScreenTriangle triangles[7];
    __local int triangle_count;
    __local uint color;
    __local int left[SW_SPAN_GROUP_SIZE / SPAN_COLUMNS], right[SW_SPAN_GROUP_SIZE / SPAN_COLUMNS];

    for (uint job = get_group_id(0); job < *deferred_count; job += get_num_groups(0)) {
        if (lane == 0) {
            const uint3 face = loadFace(faces, deferred[job]);
            const float3 u = loadVertex(vertices, face.x), v = loadVertex(vertices, face.y), w = loadVertex(vertices, face.z);
            const float4 a = project(projection, u), b = project(projection, v), c = project(projection, w);
            ScreenVertex polygon[9];
            const int size = clipTriangle(a, b, c, outcode(a) | outcode(b) | outcode(c), width, height, polygon);
            color = shadeFragment(u, v, w);
            triangle_count = 0;
            for (int i = 2; i < size; ++i) {
                ScreenVertex p = polygon[0], q = polygon[i - 1], r = polygon[i];
                long area = (long)(q.x - p.x) * (r.y - p.y) - (long)(q.y - p.y) * (r.x - p.x);
                if (!area) continue;
                if (area < 0) { const ScreenVertex tmp = q; q = r; r = tmp; area = -area; }
                triangles[triangle_count++] = depthPlane(p, q, r, (float)area);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int i = 0; i < triangle_count; ++i) {
            const ScreenTriangle t = triangles[i];
            const int start = firstRow(min(t.a.y, min(t.b.y, t.c.y)));
            const int end = firstRow(max(t.a.y, max(t.b.y, t.c.y)));
            for (int base = start; base < end; base += rows_per_group) {
                const int y = base + row;
                const int sy = y < end ? y * SUBPIXEL + HALF_PIXEL : 0;
                if (column == 0 && y < end) {
                    left[row] = 0;
                    right[row] = width;
                    intersectRow(t.a, t.b, sy, &left[row], &right[row]);
                    intersectRow(t.b, t.c, sy, &left[row], &right[row]);
                    intersectRow(t.c, t.a, sy, &left[row], &right[row]);
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                if (y < end) {
                    const float row_depth = fma(t.dzdy, (float)(sy - t.a.y), t.a.z);
                    for (int x = left[row] + column; x < right[row]; x += SPAN_COLUMNS) {
                        const float depth = fma(t.dzdx, (float)(x * SUBPIXEL + HALF_PIXEL - t.a.x), row_depth);
                        writeFragment(framebuffer + (size_t)y * width + x, depth, color);
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}
