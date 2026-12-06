#include <libgpu/context.h>
#include <libgpu/work_size.h>
#include <libgpu/shared_device_buffer.h>

#include <libgpu/cuda/cu/common.cu>

#include "helpers/rassert.cu"
#include "../defines.h"

__global__ void matrix_multiply_via_local_memory(
                       const float* a, // rows=h x cols=k
                       const float* b, // rows=k x cols=w
                             float* c, // rows=h x cols=w
                       unsigned int w,
                       unsigned int h,
                       unsigned int k)
{
    // TODO
    __shared__ float tile_a[GROUP_SIZE_Y][GROUP_SIZE_X];
    __shared__ float tile_b[GROUP_SIZE_Y][GROUP_SIZE_X];

    size_t row = blockIdx.y * blockDim.y + threadIdx.y;
    size_t col = blockIdx.x * blockDim.x + threadIdx.x;

    float sum = 0.0f;
    for (int i = 0; i < k / GROUP_SIZE_X; ++i) {
        if (row < h && col < w) {
            tile_a[threadIdx.y][threadIdx.x] = a[row * k + i * GROUP_SIZE_X + threadIdx.x];
            // was before
            // tile_b[threadIdx.y][threadIdx.x] = b[(i * GROUP_SIZE_Y + threadIdx.y) * w + col];
            // now with transposition to avoid bank conflicts
            tile_b[threadIdx.y][threadIdx.x ^ threadIdx.y] = b[(i * GROUP_SIZE_Y + threadIdx.y) * w + col];
        }
    
        __syncthreads();

        if (row < h && col < w) {
            for (int j = 0; j < GROUP_SIZE_X; ++j) {
                // was before
                // sum += tile_a[threadIdx.y][j] * tile_b[j][threadIdx.x];
                // now with transposition to avoid bank conflicts
                sum += tile_a[threadIdx.y][j] * tile_b[j][threadIdx.x ^ j];
            }
        }

        __syncthreads();
    }

    if (row < h && col < w) {
        c[row * w + col] = sum;
    }
}

namespace cuda {
void matrix_multiply_via_local_memory(const gpu::WorkSize &workSize,
            const gpu::gpu_mem_32f &a, const gpu::gpu_mem_32f &b, gpu::gpu_mem_32f &c, unsigned int w, unsigned int h, unsigned int k)
{
    gpu::Context context;
    rassert(context.type() == gpu::Context::TypeCUDA, 34523543124312, context.type());
    cudaStream_t stream = context.cudaStream();
    ::matrix_multiply_via_local_memory<<<workSize.cuGridSize(), workSize.cuBlockSize(), 0, stream>>>(a.cuptr(), b.cuptr(), c.cuptr(), w, h, k);
    CUDA_CHECK_KERNEL(stream);
}
} // namespace cuda
