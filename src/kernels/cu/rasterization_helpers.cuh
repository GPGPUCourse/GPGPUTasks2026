#pragma once

#include <cuda_runtime.h>

#include "../shared_structs/projection_gpu_shared.h"
#include "rasterization_types.cuh"

namespace cuda::rasterization {

__device__ inline float projectRow(const float* const row, const float3 p)
{
    return fmaf(row[0], p.x, fmaf(row[1], p.y, fmaf(row[2], p.z, row[3])));
}

__device__ inline float4 project(const ProjectionGPU& projection, const float3 p)
{
    const auto& r = projection.rows;
    return { projectRow(r[0], p), projectRow(r[1], p), projectRow(r[2], p), projectRow(r[3], p) };
}

__device__ inline float clamp01(const float x) { return x > 0.0f ? fminf(1.0f, x) : 0.0f; }

__device__ inline uint32_t encodeNormal(const float n)
{
    return static_cast<uint32_t>(roundf(255.0f * clamp01(0.5f * n + 0.5f)));
}

__device__ inline uint32_t shadeFragment(const float3 a, const float3 b, const float3 c)
{
    const float3 u { b.x - a.x, b.y - a.y, b.z - a.z };
    const float3 v { c.x - a.x, c.y - a.y, c.z - a.z };
    const float3 n { u.y * v.z - u.z * v.y, u.z * v.x - u.x * v.z, u.x * v.y - u.y * v.x };
    const float length = sqrtf(n.x * n.x + n.y * n.y + n.z * n.z);
    if (!(length > 0.0f))
        return 0;
    return encodeNormal(n.x / length) | (encodeNormal(n.y / length) << 8) | (encodeNormal(n.z / length) << 16);
}

__device__ inline ScreenVertex toScreen(const float4 p, const int width, const int height)
{
    return { static_cast<int>(roundf(clamp01(0.5f * (p.x / p.w + 1.0f)) * width * SUBPIXEL)),
        static_cast<int>(roundf(clamp01(0.5f * (p.y / p.w + 1.0f)) * height * SUBPIXEL)),
        clamp01(p.z / p.w) };
}

__device__ __forceinline__ float planeDistance(const float4 p, const int plane)
{
    switch (plane) {
    case 0:
        return p.z; // near
    case 1:
        return p.w - p.z; // far
    case 2:
        return p.w + p.x; // left
    case 3:
        return p.w - p.x; // right
    case 4:
        return p.w + p.y; // top
    default:
        return p.w - p.y; // bottom
    }
}

__device__ inline float4 clipIntersection(float4 a, float4 b, float da, float db)
{
    // Interpolate from the inside endpoint, so shared edges clip identically.
    if (da < 0.0f) {
        const auto tmp = a;
        a = b;
        b = tmp;
        const float d = da;
        da = db;
        db = d;
    }
    const float t = da / (da - db);
    return { fmaf(t, b.x - a.x, a.x), fmaf(t, b.y - a.y, a.y),
        fmaf(t, b.z - a.z, a.z), fmaf(t, b.w - a.w, a.w) };
}

__device__ inline int clipPolygonAgainstPlane(
    const float4* const __restrict__ input,
    const int size,
    float4* const __restrict__ output,
    const int plane)
{
    int count = 0;

    float4 prev = input[size - 1];
    float dp = planeDistance(prev, plane);

    for (int i = 0; i < size; ++i) {
        const float4 curr = input[i];
        const float dc = planeDistance(curr, plane);

        if ((dp < 0.0f && dc > 0.0f)
            || (dp > 0.0f && dc < 0.0f)) {
            output[count++] = clipIntersection(prev, curr, dp, dc);
        }

        if (dc >= 0.0f)
            output[count++] = curr;

        prev = curr;
        dp = dc;
    }

    return count;
}

__device__ inline int clipTriangle(
    const float4 a, const float4 b, const float4 c,
    float4* const polygon)
{
    unsigned clip_mask = 0;

#pragma unroll
    for (int plane = 0; plane < 6; ++plane) {
        const bool ca = planeDistance(a, plane) < 0.0f;
        const bool cb = planeDistance(b, plane) < 0.0f;
        const bool cc = planeDistance(c, plane) < 0.0f;

        if (ca && cb && cc)
            return 0;

        if (ca || cb || cc)
            clip_mask |= 1u << plane;
    }

    polygon[0] = a;
    polygon[1] = b;
    polygon[2] = c;

    if (!clip_mask)
        return 3;

    float4 temporary[9];
    float4* input = polygon;
    float4* output = temporary;
    int size = 3;

    for (int plane = 0; plane < 6; ++plane) {
        if (!(clip_mask & (1u << plane)))
            continue;

        const int count = clipPolygonAgainstPlane(
            input, size, output, plane);

        if (count < 3)
            return 0;

        size = count;

        float4* const tmp = input;
        input = output;
        output = tmp;
    }

    if (input != polygon) {
        for (int i = 0; i < size; ++i)
            polygon[i] = input[i];
    }

    return size;
}

__device__ __forceinline__ bool insideEdge(
    const ScreenVertex& a,
    const ScreenVertex& b,
    const int px,
    const int py)
{
    const int64_t value = int64_t(b.x - a.x) * (py - a.y)
        - int64_t(b.y - a.y) * (px - a.x);

    const bool top_left = b.y < a.y || (b.y == a.y && b.x > a.x);

    return value > 0 || (value == 0 && top_left);
}

constexpr uint64_t NO_FRAGMENT = ~uint64_t { 0 };

__device__ __forceinline__ uint64_t fragmentAt(
    const ScreenTriangle& triangle, const int px, const int py)
{
    if (!insideEdge(triangle.a, triangle.b, px, py)
        || !insideEdge(triangle.b, triangle.c, px, py)
        || !insideEdge(triangle.c, triangle.a, px, py))
        return NO_FRAGMENT;

    const float row_depth = fmaf(
        triangle.dzdy, float(py - triangle.a.y), triangle.a.z);
    const float depth = clamp01(fmaf(
        triangle.dzdx, float(px - triangle.a.x), row_depth));

    return (uint64_t(__float_as_uint(depth)) << 32) | triangle.color;
}

}
