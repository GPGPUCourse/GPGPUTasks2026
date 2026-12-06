#pragma once

#include <cuda_runtime.h>

namespace cuda::rasterization {

void build_offsets(
    const unsigned int* const __restrict__ counts,
    unsigned int* const __restrict__ offsets,
    const unsigned int n,
    const cudaStream_t stream);

}