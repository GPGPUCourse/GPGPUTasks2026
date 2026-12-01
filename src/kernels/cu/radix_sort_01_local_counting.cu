#include <libgpu/context.h>
#include <libgpu/work_size.h>
#include <libgpu/shared_device_buffer.h>

#include <libgpu/cuda/cu/common.cu>

#include "helpers/rassert.cu"
#include "../defines.h"

__global__ void radix_sort_01_local_counting(
    const unsigned int* buffer1,
          unsigned int* ones_ones_buffer,
          unsigned int* ones_zeros_buffer,
    unsigned int bit_offset,
    unsigned int n)
{
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= n) {
        return;
    }

    const unsigned int bit = (buffer1[index] >> bit_offset) & 1;
    ones_ones_buffer[index] = bit;
    ones_zeros_buffer[index] = 1 - bit;
}

namespace cuda {
void radix_sort_01_local_counting(const gpu::WorkSize &workSize,
            const gpu::gpu_mem_32u &buffer1, gpu::gpu_mem_32u &ones_ones_buffer, gpu::gpu_mem_32u &ones_zeros_buffer, unsigned int bit_offset, unsigned int n)
{
    gpu::Context context;
    rassert(context.type() == gpu::Context::TypeCUDA, 34523543124312, context.type());
    cudaStream_t stream = context.cudaStream();
    ::radix_sort_01_local_counting<<<workSize.cuGridSize(), workSize.cuBlockSize(), 0, stream>>>(buffer1.cuptr(), ones_ones_buffer.cuptr(), ones_zeros_buffer.cuptr(), bit_offset, n);
    CUDA_CHECK_KERNEL(stream);
}
} // namespace cuda
