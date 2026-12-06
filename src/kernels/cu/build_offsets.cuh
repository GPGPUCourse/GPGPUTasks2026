#pragma once

#include <cuda_runtime.h>

namespace cuda::rasterization {

void build_offsets(
    const unsigned int* const counts,
    unsigned int* const offsets,
    const unsigned int n,
    const cudaStream_t stream);

}