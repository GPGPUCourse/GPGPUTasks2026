#include "build_offsets.cuh"

#include <thrust/fill.h>
#include <thrust/scan.h>
#include <thrust/system/cuda/execution_policy.h>

namespace cuda::rasterization {

void build_offsets(
    const unsigned int* const __restrict__ counts,
    unsigned int* const __restrict__ offsets,
    const unsigned int n,
    const cudaStream_t stream)
{
    const auto policy = thrust::cuda::par.on(stream);

    thrust::fill_n(policy, offsets, 1, 0u);

    thrust::inclusive_scan(
        policy, counts, counts + n, offsets + 1);
}

}