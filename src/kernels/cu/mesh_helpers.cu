#pragma once
#include <cuda_runtime.h>

namespace {
__device__ float3 loadVertex(const float* vertices, unsigned int vi)
{
    return {__ldg(&vertices[3 * vi + 0]), __ldg(&vertices[3 * vi + 1]), __ldg(&vertices[3 * vi + 2])};
}

__device__ uint3 loadFace(const unsigned int* faces, unsigned int fi)
{
    return {__ldg(&faces[3 * fi + 0]), __ldg(&faces[3 * fi + 1]), __ldg(&faces[3 * fi + 2])};
}
}
