#include <libgpu/context.h>
#include <libgpu/work_size.h>
#include <libgpu/shared_device_buffer.h>

#include <libgpu/cuda/cu/common.cu>

#include "helpers/rassert.cu"
#include "../defines.h"

__global__ void prefix_sum_01_reduction(
    const unsigned int* prev,
    unsigned int* reduced,
    unsigned int offset,
    unsigned int n)
{
    unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index + 1 < n && index % 2 == 0) {
        reduced[index / 2 + offset + n] = prev[index + offset] + prev[index + offset + 1];
    }
}

// 1 2 3 4 5 6 7 8 9
// 1 + 2, 3 + 4, 5 + 6, 7 + 8
// 3, 7, 11, 15, 10, 26

namespace cuda {
void prefix_sum_01_reduction(const gpu::WorkSize &workSize,
            const gpu::gpu_mem_32u &pow2_sum, gpu::gpu_mem_32u &next_pow2_sum, unsigned int offset, unsigned int n)
{
    gpu::Context context;
    rassert(context.type() == gpu::Context::TypeCUDA, 34523543124312, context.type());
    cudaStream_t stream = context.cudaStream();
    ::prefix_sum_01_reduction<<<workSize.cuGridSize(), workSize.cuBlockSize(), 0, stream>>>(pow2_sum.cuptr(), next_pow2_sum.cuptr(), offset, n);
    CUDA_CHECK_KERNEL(stream);
}
} // namespace cuda
