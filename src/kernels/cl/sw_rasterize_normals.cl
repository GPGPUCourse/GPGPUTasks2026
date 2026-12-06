#ifdef __CLION_IDE__
#include <libgpu/opencl/cl/clion_defines.cl>
#endif

#ifndef RASTERIZE_SPLIT_DEPTH_TEST
#pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable
#endif
#pragma OPENCL FP_CONTRACT OFF

#include "../defines.h"
#include "../shared_structs/projection_gpu_shared.h"
#include "mesh_helpers.cl"

#define SUBPIXEL 256
#define HALF_PIXEL (SUBPIXEL / 2)
#define CLIP_PLANE_COUNT 6
#define TRIANGLE_OUTSIDE_FRUSTUM (1u << CLIP_PLANE_COUNT)

typedef struct {
    int x;
    int y;
    float z;
} ScreenVertex;

typedef struct {
    ScreenVertex first_vertex;
    ScreenVertex second_vertex;
    ScreenVertex third_vertex;
    float depth_per_subpixel_x;
    float depth_per_subpixel_y;
    int first_column;
    int end_column;
    int first_row;
    int end_row;
} ScreenTriangle;

typedef struct {
    int first;
    int end;
    bool left;
    int x;
    int step;
    long error;
    long stepError;
    long divisor;
} EdgeWalker;

typedef struct {
#ifdef RASTERIZE_SPLIT_DEPTH_TEST
    __global uint *depths;
    __global uint *colors;
    bool write_depth;
#else
    __global ulong *packed;
#endif
} Framebuffer;

static inline float projectRow(const float *row, float3 p)
{
    return fma(
        row[0],
        p.x,
        fma(row[1], p.y, fma(row[2], p.z, row[3])));
}

static inline float4 project(ProjectionGPU projection, float3 p)
{
    return (float4)(
        projectRow(projection.rows[0], p),
        projectRow(projection.rows[1], p),
        projectRow(projection.rows[2], p),
        projectRow(projection.rows[3], p));
}

static inline ScreenVertex toScreen(float4 p, int width, int height)
{
    return (ScreenVertex){
        (int)round(clamp(0.5f * (p.x / p.w + 1.0f), 0.0f, 1.0f) * width * SUBPIXEL),
        (int)round(clamp(0.5f * (p.y / p.w + 1.0f), 0.0f, 1.0f) * height * SUBPIXEL),
        clamp(p.z / p.w, 0.0f, 1.0f)
    };
}

static inline int firstPixel(int subpixel_coordinate)
{
    return (subpixel_coordinate - HALF_PIXEL + SUBPIXEL - 1) / SUBPIXEL;
}

static inline bool prepareScreenTriangle(
    ScreenVertex first_vertex,
    ScreenVertex second_vertex,
    ScreenVertex third_vertex,
    int width,
    int height,
    ScreenTriangle *triangle)
{
    long area = (long)(second_vertex.x - first_vertex.x) * (third_vertex.y - first_vertex.y) -
        (long)(second_vertex.y - first_vertex.y) * (third_vertex.x - first_vertex.x);
    if (area == 0) {
        return false;
    }
    if (area < 0) {
        const ScreenVertex previous_second_vertex = second_vertex;
        second_vertex = third_vertex;
        third_vertex = previous_second_vertex;
        area = -area;
    }

    const int second_x_offset = second_vertex.x - first_vertex.x;
    const int second_y_offset = second_vertex.y - first_vertex.y;
    const int third_x_offset = third_vertex.x - first_vertex.x;
    const int third_y_offset = third_vertex.y - first_vertex.y;
    const float second_depth_offset = second_vertex.z - first_vertex.z;
    const float third_depth_offset = third_vertex.z - first_vertex.z;
    const int max_x = max(first_vertex.x, max(second_vertex.x, third_vertex.x));
    const int max_y = max(first_vertex.y, max(second_vertex.y, third_vertex.y));

    *triangle = (ScreenTriangle){
        .first_vertex = first_vertex,
        .second_vertex = second_vertex,
        .third_vertex = third_vertex,
        .depth_per_subpixel_x = (second_depth_offset * third_y_offset - third_depth_offset * second_y_offset) / (float)area,
        .depth_per_subpixel_y = (second_x_offset * third_depth_offset - third_x_offset * second_depth_offset) / (float)area,
        .first_column = firstPixel(min(first_vertex.x, min(second_vertex.x, third_vertex.x))),
        .end_column = min(width, (max_x + HALF_PIXEL) / SUBPIXEL),
        .first_row = firstPixel(min(first_vertex.y, min(second_vertex.y, third_vertex.y))),
        .end_row = min(height, firstPixel(max_y)),
    };
    return true;
}

static inline bool usesTiles(ScreenTriangle triangle)
{
    const int column_count = triangle.end_column - triangle.first_column;
    const int row_count = triangle.end_row - triangle.first_row;
    return column_count > 0 && row_count > 0 &&
        (size_t)column_count * row_count > RASTER_TILE_MIN_PIXELS;
}

static inline float triangleRowDepth(ScreenTriangle triangle, int sample_y)
{
    return fma(
        triangle.depth_per_subpixel_y,
        (float)(sample_y - triangle.first_vertex.y),
        triangle.first_vertex.z);
}

static inline float triangleFragmentDepth(ScreenTriangle triangle, int sample_x, float row_depth)
{
    const float depth = fma(
        triangle.depth_per_subpixel_x,
        (float)(sample_x - triangle.first_vertex.x),
        row_depth);
    return depth > 0.0f ? min(1.0f, depth) : 0.0f;
}

static inline int floorQuotient(long n, long d, long *remainder)
{
    int q = (int)(n / d);
    *remainder = n % d;
    if (*remainder < 0) {
        --q;
        *remainder += d;
    }
    return q;
}

// Bresenham: represent the intersection as a quotient and a remainder, then
// advance one row with an integer step and an error carry.
static inline EdgeWalker makeEdgeWalker(ScreenVertex a, ScreenVertex b)
{
    EdgeWalker edge;
    edge.left = a.y > b.y;

    if (edge.left) {
        ScreenVertex tmp = a;
        a = b;
        b = tmp;
    }

    edge.first = firstPixel(a.y);
    edge.end = firstPixel(b.y);

    if (edge.first == edge.end) {
        return edge;
    }

    const long dx = b.x - a.x, dy = b.y - a.y;
    edge.divisor = dy * SUBPIXEL;
    const long n = (a.x - HALF_PIXEL) * dy + 
        dx * (edge.first * SUBPIXEL + HALF_PIXEL - a.y);

    edge.x = floorQuotient(
        n,
        edge.divisor,
        &edge.error);

    edge.step = floorQuotient(
        dx * SUBPIXEL,
        edge.divisor,
        &edge.stepError);

    return edge;
}

static inline uint shadeFragment(float3 v0, float3 v1, float3 v2)
{
    const float3 n = cross(v1 - v0, v2 - v0);
    const float len = sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
    
    if (!(len > 0.0f)) {
        return 0;
    }
    
    const uint3 c = convert_uint3(round(255.0f * clamp(0.5f * (n / len) + 0.5f, 0.0f, 1.0f)));

    return c.x | (c.y << 8) | (c.z << 16);
}

static inline void writeFragment(
    Framebuffer framebuffer,
    size_t pixel_index,
    float depth,
    uint color)
{
#ifdef RASTERIZE_SPLIT_DEPTH_TEST
    const uint depth_bits = as_uint(depth);
    if (framebuffer.write_depth) {
        atomic_min(&framebuffer.depths[pixel_index], depth_bits);
    } else if (depth_bits == framebuffer.depths[pixel_index]) {
        atomic_min(&framebuffer.colors[pixel_index], color);
    }
#else
    volatile __global ulong *pixel = &framebuffer.packed[pixel_index];
    // cl_khr_int64_base_atomics supplies CAS, not atom_min. Read atomically too.
    const ulong key = ((ulong)as_uint(depth) << 32) | color;
    const ulong empty = ~(ulong)0;
    ulong previous = atom_cmpxchg(pixel, empty, empty);

    while (key < previous) {
        const ulong observed = atom_cmpxchg(pixel, previous, key);
        if (observed == previous) {
            break;
        }
        previous = observed;
    }
#endif
}

static inline void rasterizeScreenTriangle(
    ScreenVertex first_vertex,
    ScreenVertex second_vertex,
    ScreenVertex third_vertex,
    int width,
    int height,
    uint color,
    bool skip_tiled_triangles,
    Framebuffer framebuffer)
{
    ScreenTriangle triangle;
    const bool has_area = prepareScreenTriangle(
        first_vertex,
        second_vertex,
        third_vertex,
        width,
        height,
        &triangle);

    if (!has_area) {
        return;
    }

    const bool skip_triangle = skip_tiled_triangles && usesTiles(triangle);
    if (skip_triangle) {
        return;
    }

    EdgeWalker edges[3] = {
        makeEdgeWalker(triangle.first_vertex, triangle.second_vertex),
        makeEdgeWalker(triangle.second_vertex, triangle.third_vertex),
        makeEdgeWalker(triangle.third_vertex, triangle.first_vertex),
    };

    for (int y = triangle.first_row; y < triangle.end_row; ++y) {
        int left = triangle.first_column;
        int right = triangle.end_column;

        for (int e = 0; e < 3; ++e) {
            EdgeWalker *edge = &edges[e];
            if (y < edge->first || y >= edge->end) {
                continue;
            }

            const int x = edge->x + (edge->error != 0);
            if (edge->left) {
                left = max(left, x);
            } else {
                right = min(right, x);
            }

            edge->x += edge->step;
            edge->error += edge->stepError;
            
            if (edge->error >= edge->divisor) {
                ++edge->x;
                edge->error -= edge->divisor;
            }
        }

        // Top-left fill rule: [left, right), pixel centers at .5.
        const float row_depth = triangleRowDepth(triangle, y * SUBPIXEL + HALF_PIXEL);

        for (int x = left; x < right; ++x) {
            const float depth = triangleFragmentDepth(
                triangle,
                x * SUBPIXEL + HALF_PIXEL,
                row_depth);

            writeFragment(framebuffer, (size_t)y * width + x, depth, color);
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

static inline uint triangleClipMask(
    float4 first_vertex,
    float4 second_vertex,
    float4 third_vertex)
{
    uint clip_mask = 0;
    for (int plane = 0; plane < CLIP_PLANE_COUNT; ++plane) {
        const bool first_outside = planeDistance(first_vertex, plane) < 0.0f;
        const bool second_outside = planeDistance(second_vertex, plane) < 0.0f;
        const bool third_outside = planeDistance(third_vertex, plane) < 0.0f;

        if (first_outside && second_outside && third_outside) {
            return TRIANGLE_OUTSIDE_FRUSTUM;
        }
        if (first_outside || second_outside || third_outside) {
            clip_mask |= 1u << plane;
        }
    }

    return clip_mask;
}

static inline void rasterizeTriangle(
    float4 a,
    float4 b,
    float4 c,
    int width,
    int height,
    uint color,
    bool skip_tiled_triangles,
    Framebuffer framebuffer)
{
    const uint clip_mask = triangleClipMask(a, b, c);
    if (clip_mask == TRIANGLE_OUTSIDE_FRUSTUM) {
        return;
    }

    if (clip_mask == 0) {
        rasterizeScreenTriangle(
            toScreen(a, width, height),
            toScreen(b, width, height),
            toScreen(c, width, height),
            width,
            height,
            color,
            skip_tiled_triangles,
            framebuffer);
        return;
    }

    // Homogeneous Sutherland–Hodgman clipping, then triangulate the polygon.
    float4 polygons[2][9] = {{a, b, c}};
    int input = 0, size = 3;

    for (int plane = 0; plane < CLIP_PLANE_COUNT; ++plane) {
        if (!(clip_mask & (1u << plane))) {
            continue;
        }

        int count = 0;
        float4 prev = polygons[input][size - 1];
        float dp = planeDistance(prev, plane);

        for (int i = 0; i < size; ++i) {
            const float4 curr = polygons[input][i];
            const float dc = planeDistance(curr, plane);

            if ((dp < 0.0f && dc > 0.0f) || (dp > 0.0f && dc < 0.0f)) {
                polygons[1 - input][count++] = clipIntersection(prev, curr, dp, dc);
            }

            if (dc >= 0.0f) {
                polygons[1 - input][count++] = curr;
            }

            prev = curr;
            dp = dc;
        }

        if (count < 3) {
            return;
        }
        size = count;
        input = 1 - input;
    }

    const ScreenVertex first = toScreen(polygons[input][0], width, height);

    for (int i = 2; i < size; ++i) {
        rasterizeScreenTriangle(
            first,
            toScreen(polygons[input][i - 1], width, height),
            toScreen(polygons[input][i], width, height),
            width,
            height,
            color,
            false,
            framebuffer);
    }
}

__kernel void sw_rasterize_normals(
    __global const float *vertices,
    __global const uint *faces,
#ifdef RASTERIZE_SPLIT_DEPTH_TEST
    __global uint *depths,
    __global uint *colors,
    uint write_depth,
#else
    __global ulong *packed,
#endif
    uint skip_tiled_triangles,
    ProjectionGPU projection,
    uint nfaces,
    int width,
    int height)
{
    const uint face_id = get_global_id(0);
    if (face_id >= nfaces) {
        return;
    }

    const uint3 face = loadFace(faces, face_id);
    const float3 v0 = loadVertex(vertices, face.x);
    const float3 v1 = loadVertex(vertices, face.y);
    const float3 v2 = loadVertex(vertices, face.z);

#ifdef RASTERIZE_SPLIT_DEPTH_TEST
    const Framebuffer framebuffer = {depths, colors, write_depth != 0};
#else
    const Framebuffer framebuffer = {packed};
#endif

    // A flat normal is the same for every fragment of this triangle.
    const uint color = shadeFragment(v0, v1, v2);

    rasterizeTriangle(
        project(projection, v0),
        project(projection, v1),
        project(projection, v2),
        width,
        height,
        color,
        skip_tiled_triangles != 0,
        framebuffer);
}

static inline bool coversEdge(
    ScreenVertex start,
    ScreenVertex end,
    int sample_x,
    int sample_y)
{
    const int edge_x = end.x - start.x;
    const int edge_y = end.y - start.y;
    const long side = (long)edge_x * (sample_y - start.y) -
        (long)edge_y * (sample_x - start.x);

    const bool includes_boundary = edge_y < 0 || (edge_y == 0 && edge_x > 0);

    return side > 0 || (side == 0 && includes_boundary);
}

static inline long maximumTileEdgeValue(
    ScreenVertex start,
    int edge_x,
    int edge_y,
    int tile_sample_x,
    int tile_sample_y)
{
    const int sample_span = (RASTER_TILE_SIZE - 1) * SUBPIXEL;
    const int sample_x = tile_sample_x + (edge_y < 0 ? sample_span : 0);
    const int sample_y = tile_sample_y + (edge_x > 0 ? sample_span : 0);

    const bool includes_boundary = edge_y < 0 || (edge_y == 0 && edge_x > 0);

    return (long)edge_x * (sample_y - start.y) -
        (long)edge_y * (sample_x - start.x) -
        !includes_boundary;
}

__kernel void bin_rasterize_triangles(
    __global const float *vertices,
    __global const uint *faces,
    ProjectionGPU projection,
    uint face_count,
    int width,
    int height,
    __global uint *tile_write_heads,
    __global uint *triangle_ids,
    uint write_triangle_ids)
{
    const size_t face_index = get_global_id(0);
    if (face_index >= face_count) {
        return;
    }

    const uint3 face = loadFace(faces, (uint)face_index);

    const float4 first_vertex = project(
        projection,
        loadVertex(vertices, face.x));
    const float4 second_vertex = project(
        projection,
        loadVertex(vertices, face.y));
    const float4 third_vertex = project(
        projection, 
        loadVertex(vertices, face.z));

    const bool is_fully_inside = triangleClipMask(
        first_vertex,
        second_vertex,
        third_vertex) == 0;

    if (!is_fully_inside) {
        return;
    }

    ScreenTriangle triangle;
    const bool has_area = prepareScreenTriangle(
        toScreen(first_vertex, width, height),
        toScreen(second_vertex, width, height),
        toScreen(third_vertex, width, height),
        width,
        height,
        &triangle);

    if (!has_area) {
        return;
    }

    const bool use_tiles = usesTiles(triangle);
    if (!use_tiles) {
        return;
    }

    const size_t tile_columns = ((size_t)width + RASTER_TILE_SIZE - 1) / RASTER_TILE_SIZE;
    const int first_tile_column = triangle.first_column / RASTER_TILE_SIZE;
    const int last_tile_column = (triangle.end_column - 1) / RASTER_TILE_SIZE;
    const int first_tile_row = triangle.first_row / RASTER_TILE_SIZE;
    const int last_tile_row = (triangle.end_row - 1) / RASTER_TILE_SIZE;

    const int tile_step = RASTER_TILE_SIZE * SUBPIXEL;
    const int first_sample_x = first_tile_column * tile_step + HALF_PIXEL;
    const int first_sample_y = first_tile_row * tile_step + HALF_PIXEL;

    const int3 edge_x = (int3)(
        triangle.second_vertex.x - triangle.first_vertex.x,
        triangle.third_vertex.x - triangle.second_vertex.x,
        triangle.first_vertex.x - triangle.third_vertex.x);

    const int3 edge_y = (int3)(
        triangle.second_vertex.y - triangle.first_vertex.y,
        triangle.third_vertex.y - triangle.second_vertex.y,
        triangle.first_vertex.y - triangle.third_vertex.y);

    const long3 column_step = -convert_long3(edge_y) * tile_step;
    const long3 row_step = convert_long3(edge_x) * tile_step;

    long3 row_edge_values = (long3)(
        maximumTileEdgeValue(
            triangle.first_vertex,
            edge_x.x,
            edge_y.x,
            first_sample_x,
            first_sample_y),
        maximumTileEdgeValue(
            triangle.second_vertex,
            edge_x.y,
            edge_y.y,
            first_sample_x,
            first_sample_y),
        maximumTileEdgeValue(
            triangle.third_vertex,
            edge_x.z,
            edge_y.z,
            first_sample_x,
            first_sample_y));

    for (
        int tile_row = first_tile_row;
        tile_row <= last_tile_row;
        ++tile_row)
    {
        long3 edge_values = row_edge_values;
        row_edge_values += row_step;

        for (
            int tile_column = first_tile_column;
            tile_column <= last_tile_column;
            ++tile_column)
        {
            const bool tile_can_be_covered = all(edge_values >= (long3)(0));
            edge_values += column_step;

            if (!tile_can_be_covered) {
                continue;
            }

            const size_t tile_index = (size_t)tile_row * tile_columns + tile_column;
            const uint offset = atomic_inc(&tile_write_heads[tile_index]);

            if (write_triangle_ids != 0) {
                triangle_ids[offset] = (uint)face_index;
            }
        }
    }
}

__attribute__((reqd_work_group_size(RASTER_TILE_SIZE, RASTER_TILE_SIZE, 1)))
__kernel void rasterize_normal_tiles(
    __global const float *vertices,
    __global const uint *faces,
    ProjectionGPU projection,
    int width,
    int height,
    __global const uint *tile_offsets,
    __global const uint *triangle_ids,
#ifdef RASTERIZE_SPLIT_DEPTH_TEST
    __global uint *depths,
    __global uint *colors)
#else
    __global ulong *packed)
#endif
{
    const size_t tile_index = get_group_id(1) * get_num_groups(0) + get_group_id(0);
    const uint first = tile_offsets[tile_index];
    const uint end = tile_offsets[tile_index + 1];

    if (first == end) {
        return;
    }

    const int pixel_x = get_global_id(0);
    const int pixel_y = get_global_id(1);
    const bool in_frame = pixel_x < width && pixel_y < height;
    const size_t pixel_index = (size_t)pixel_y * width + pixel_x;
    const int sample_x = pixel_x * SUBPIXEL + HALF_PIXEL;
    const int sample_y = pixel_y * SUBPIXEL + HALF_PIXEL;

#ifdef RASTERIZE_SPLIT_DEPTH_TEST
    uint closest_depth = in_frame ? depths[pixel_index] : ~0u;
    uint closest_color = in_frame ? colors[pixel_index] : ~0u;
#else
    const ulong closest_fragment = in_frame ? packed[pixel_index] : ~(ulong)0;
    uint closest_depth = (uint)(closest_fragment >> 32);
    uint closest_color = (uint)closest_fragment;
#endif

    const uint batch_capacity = RASTER_TILE_SIZE * RASTER_TILE_SIZE;
    const uint local_index = get_local_id(1) * RASTER_TILE_SIZE + get_local_id(0);

    __local ScreenTriangle batch_triangles[RASTER_TILE_SIZE * RASTER_TILE_SIZE];
    __local uint batch_colors[RASTER_TILE_SIZE * RASTER_TILE_SIZE];

    uint batch_start = first;
    while (batch_start < end) {
        const uint batch_size = min(batch_capacity, end - batch_start);
    
        if (local_index < batch_size) {
            const uint3 face = loadFace(faces, triangle_ids[batch_start + local_index]);
            const float3 first_vertex = loadVertex(vertices, face.x);
            const float3 second_vertex = loadVertex(vertices, face.y);
            const float3 third_vertex = loadVertex(vertices, face.z);

            ScreenTriangle triangle = {0};

            prepareScreenTriangle(
                toScreen(project(projection, first_vertex), width, height),
                toScreen(project(projection, second_vertex), width, height),
                toScreen(project(projection, third_vertex), width, height),
                width, height, &triangle);

            batch_triangles[local_index] = triangle;
            batch_colors[local_index] = shadeFragment(first_vertex, second_vertex, third_vertex);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (in_frame) {
            for (uint index = 0; index < batch_size; ++index) {
                const ScreenTriangle triangle = batch_triangles[index];
                
                const bool in_triangle_bounds = pixel_x >= triangle.first_column && 
                    pixel_x < triangle.end_column &&
                    pixel_y >= triangle.first_row && 
                    pixel_y < triangle.end_row;

                if (!in_triangle_bounds) {
                    continue;
                }

                const bool covers_pixel = coversEdge(triangle.first_vertex, triangle.second_vertex, sample_x, sample_y) &&
                    coversEdge(triangle.second_vertex, triangle.third_vertex, sample_x, sample_y) &&
                    coversEdge(triangle.third_vertex, triangle.first_vertex, sample_x, sample_y);

                if (!covers_pixel) {
                    continue;
                }

                const float row_depth = triangleRowDepth(triangle, sample_y);
                const uint depth = as_uint(triangleFragmentDepth(triangle, sample_x, row_depth));

                if (depth < closest_depth) {
                    closest_depth = depth;
                    closest_color = batch_colors[index];
                }
                else if (depth == closest_depth) {
                    closest_color = min(closest_color, batch_colors[index]);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        batch_start += batch_size;
    }

    if (in_frame) {
#ifdef RASTERIZE_SPLIT_DEPTH_TEST
        depths[pixel_index] = closest_depth;
        colors[pixel_index] = closest_color;
#else
        packed[pixel_index] = ((ulong)closest_depth << 32) | closest_color;
#endif
    }
}
