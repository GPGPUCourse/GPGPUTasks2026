#include <libgpu/context.h>
#include <libgpu/work_size.h>
#include <libgpu/shared_device_buffer.h>

#include <libgpu/cuda/cu/common.cu>

#include "helpers/rassert.cu"
#include "../defines.h"

__global__ void radix_sort_04_scatter(
    const unsigned int* curr_input_buffer,
    const unsigned int* ones_ones_buffer_gpu,
    const unsigned int* ones_ones_prefsum_gpu,
    const unsigned int* ones_zeros_prefsum_gpu,
          unsigned int* curr_output_buffer,
    unsigned int n)
{
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= n) {
        return;
    }

    const unsigned int zeros_count = ones_zeros_prefsum_gpu[n - 1];
    if (ones_ones_buffer_gpu[index] == 1) {
        curr_output_buffer[zeros_count + ones_ones_prefsum_gpu[index] - 1] = curr_input_buffer[index];
    } else {
        curr_output_buffer[ones_zeros_prefsum_gpu[index] - 1] = curr_input_buffer[index];
    }
}

namespace cuda {
void radix_sort_04_scatter(const gpu::WorkSize &workSize,
    const gpu::gpu_mem_32u &curr_input_buffer, const gpu::gpu_mem_32u &ones_ones_buffer, const gpu::gpu_mem_32u &ones_ones_prefsum,
    const gpu::gpu_mem_32u &ones_zeros_prefsum, gpu::gpu_mem_32u &curr_output_buffer, unsigned int n)
{
    gpu::Context context;
    rassert(context.type() == gpu::Context::TypeCUDA, 34523543124312, context.type());
    cudaStream_t stream = context.cudaStream();
    ::radix_sort_04_scatter<<<workSize.cuGridSize(), workSize.cuBlockSize(), 0, stream>>>(curr_input_buffer.cuptr(), ones_ones_buffer.cuptr(), ones_ones_prefsum.cuptr(), ones_zeros_prefsum.cuptr(), curr_output_buffer.cuptr(), n);
    CUDA_CHECK_KERNEL(stream);
}
} // namespace cuda
