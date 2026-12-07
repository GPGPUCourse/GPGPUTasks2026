#pragma once
#include <cuda_runtime.h>

namespace cuda::rasterization {
__device__ inline float3 loadVertex(const float* const vertices, const unsigned int vi)
{
    return { vertices[3 * vi + 0], vertices[3 * vi + 1], vertices[3 * vi + 2] };
}

__device__ inline uint3 loadFace(const unsigned int* const faces, const unsigned int fi)
{
    return { faces[3 * fi + 0], faces[3 * fi + 1], faces[3 * fi + 2] };
}
}
