#include <libgpu/context.h>
#include <libgpu/work_size.h>
#include <libgpu/shared_device_buffer.h>

#include <libgpu/cuda/cu/common.cu>

#include "helpers/rassert.cu"
#include "../defines.h"

__global__ void prefix_sum_02_prefix_accumulation(
    const unsigned int* reduced,
    unsigned int* prefix_sum_accum, // we want to make it finally so that prefix_sum_accum[i] = sum[0, i]
    unsigned int n)
{
    unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= n) {
        return;
    }

    unsigned int amount = index + 1;
    unsigned int left = amount;

    unsigned int acc = 0;
    unsigned int offset = 0;
    unsigned int pow = 0;
    while (left >= (1 << (pow + 1))) {
        offset += n >> pow;
        pow += 1;
    }

    while (left > 0) {
        acc += reduced[offset + ((amount - left) >> pow)];
        left -= 1 << pow;

        while (left > 0 && left < (1 << pow)) {
            pow -= 1;
            offset -= n >> pow;
        }
    }
    prefix_sum_accum[index] = acc;
}

// index = 7 = 4 + 2 + 1

namespace cuda {
void prefix_sum_02_prefix_accumulation(const gpu::WorkSize &workSize,
            const gpu::gpu_mem_32u &reduced, gpu::gpu_mem_32u &prefix_sum_accum, unsigned int n)
{
    gpu::Context context;
    rassert(context.type() == gpu::Context::TypeCUDA, 34523543124312, context.type());
    cudaStream_t stream = context.cudaStream();
    ::prefix_sum_02_prefix_accumulation<<<workSize.cuGridSize(), workSize.cuBlockSize(), 0, stream>>>(reduced.cuptr(), prefix_sum_accum.cuptr(), n);
    CUDA_CHECK_KERNEL(stream);
}
} // namespace cuda
