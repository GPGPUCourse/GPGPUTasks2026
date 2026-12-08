#include <libgpu/context.h>
#include <libgpu/work_size.h>
#include <libgpu/shared_device_buffer.h>

#include <libgpu/cuda/cu/common.cu>

#include "helpers/rassert.cu"
#include "../defines.h"

__global__ void radix_sort_04_scatter(
    const unsigned int* input,
    const unsigned int* blocks,
          unsigned int* target,
    unsigned int bit,
    unsigned int n)
{
    unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;

    unsigned int blocks_amount = (n + GROUP_SIZE - 1) / GROUP_SIZE;
    unsigned int total_zeros = blocks[blocks_amount - 1];

    unsigned int block_index = index / GROUP_SIZE;
    unsigned int zeros_before_block = block_index > 0 ? blocks[block_index - 1] : 0u;
    unsigned int ones_before_block = block_index * GROUP_SIZE - zeros_before_block;

    __shared__ unsigned int prefix[GROUP_SIZE];

    unsigned int is_zero = index < n ? 1u - ((input[index] >> bit) & 1u) : 0u;
    unsigned int tid = threadIdx.x;
    prefix[tid] = is_zero;

    __syncthreads();

    for (unsigned int distance = 1; distance < blockDim.x; distance *= 2) {
        unsigned int add = tid >= distance ? prefix[tid - distance] : 0u;

        __syncthreads();

        prefix[tid] += add;

        __syncthreads();
    }

    unsigned int local_zeros_before = prefix[tid] - is_zero;

    if (index >= n) {
        return;
    }

    unsigned int target_index;
    if (is_zero) {
        target_index = zeros_before_block + local_zeros_before;
    } else {
        target_index = total_zeros + ones_before_block + (tid - local_zeros_before);
    }

    target[target_index] = input[index];
}

namespace cuda {
void radix_sort_04_scatter(const gpu::WorkSize &workSize,
    const gpu::gpu_mem_32u &buffer1, const gpu::gpu_mem_32u &buffer2, gpu::gpu_mem_32u &buffer3, unsigned int a1, unsigned int a2)
{
    gpu::Context context;
    rassert(context.type() == gpu::Context::TypeCUDA, 34523543124312, context.type());
    cudaStream_t stream = context.cudaStream();
    ::radix_sort_04_scatter<<<workSize.cuGridSize(), workSize.cuBlockSize(), 0, stream>>>(buffer1.cuptr(), buffer2.cuptr(), buffer3.cuptr(), a1, a2);
    CUDA_CHECK_KERNEL(stream);
}
} // namespace cuda
