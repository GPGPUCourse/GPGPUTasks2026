#include <libgpu/context.h>
#include <libgpu/work_size.h>
#include <libgpu/shared_device_buffer.h>

#include <libgpu/cuda/cu/common.cu>

#include "helpers/rassert.cu"
#include "../defines.h"

__global__ void radix_sort_01_local_counting(
    const unsigned int* buffer1,
    unsigned int* buffer2,
    unsigned int bit,
    unsigned int n)
{
    unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int tid = threadIdx.x;

    __shared__ unsigned int local_data[GROUP_SIZE];

    local_data[tid] = index < n ? 1u - ((buffer1[index] >> bit) & 1u) : 0u;

    __syncthreads();

    unsigned int acc = 0;
    if (tid == 0) {
        for (unsigned int i = 0; i < GROUP_SIZE; ++i) {
            acc += local_data[i];
        }

        buffer2[blockIdx.x] = acc;
    }
}

namespace cuda {
void radix_sort_01_local_counting(const gpu::WorkSize &workSize,
            const gpu::gpu_mem_32u &buffer1, gpu::gpu_mem_32u &buffer2, unsigned int bit, unsigned int n)
{
    gpu::Context context;
    rassert(context.type() == gpu::Context::TypeCUDA, 34523543124312, context.type());
    cudaStream_t stream = context.cudaStream();
    ::radix_sort_01_local_counting<<<workSize.cuGridSize(), workSize.cuBlockSize(), 0, stream>>>(buffer1.cuptr(), buffer2.cuptr(), bit, n);
    CUDA_CHECK_KERNEL(stream);
}
} // namespace cuda
