#include <libgpu/context.h>
#include <libgpu/work_size.h>
#include <libgpu/shared_device_buffer.h>

#include <libgpu/cuda/cu/common.cu>

#include "../defines.h"

__global__ void sum_05_turbo(
    const unsigned int* a,
    unsigned int* sum,
    unsigned int  n)
{
    const uint index = blockIdx.x * blockDim.x + threadIdx.x;
    const uint local_index = threadIdx.x;

    const uint block_data_size = GROUP_SIZE/32;
    __shared__ uint block_data[block_data_size];

    uint me = 0;
    const uint4* a4 = (const uint4*) a;
    for (uint i = index; i < n /4; i += gridDim.x * blockDim.x){
        uint4 v = a4[i];
        me += v.x + v.y + v.z + v.w;
    }
    for (uint i = n / 4 * 4 + index; i < n; i += gridDim.x * blockDim.x){
        me += a[i];
    }

    for (int i = 16; i > 1; i /= 2){
        me += __shfl_down_sync(0xffffffff, me, i);
    }
    me += __shfl_down_sync(0xffffffff, me, 1);

    if (local_index % 32 == 0) {
        block_data[local_index / 32] = me;
    }
    __syncthreads();
    if (local_index == 0){
        for(int i = 1; i < block_data_size; i ++){
            me += block_data[i];
        }
        atomicAdd(sum, me);
    }
}

namespace cuda {
void sum_05_turbo(const gpu::WorkSize &workSize,
    const gpu::gpu_mem_32u &a, gpu::gpu_mem_32u &sum, unsigned int n)
{
    gpu::Context context;
    rassert(context.type() == gpu::Context::TypeCUDA, 6573652345239, context.type());
    cudaStream_t stream = context.cudaStream();
    ::sum_05_turbo<<<workSize.cuGridSize(), workSize.cuBlockSize(), 0, stream>>>(a.cuptr(), sum.cuptr(), n);
    CUDA_CHECK_KERNEL(stream);
}
} // namespace cuda
