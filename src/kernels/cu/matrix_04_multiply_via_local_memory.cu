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
    __shared__ float tile_a[GROUP_SIZE_Y][GROUP_SIZE_X];
    __shared__ float tile_b[GROUP_SIZE_Y][GROUP_SIZE_X];

    const unsigned int lx = threadIdx.x;
    const unsigned int ly = threadIdx.y;
    const unsigned int x = blockIdx.x * GROUP_SIZE_X + lx;
    const unsigned int y = blockIdx.y * GROUP_SIZE_Y + ly;

    float s = 0.0f;
    for (unsigned int t = 0; t < k; t += GROUP_SIZE_X) {
        tile_a[ly][lx] = (y < h && t + lx < k) ? a[y * k + t + lx] : 0.0f;
        tile_b[ly][lx] = (t + ly < k && x < w) ? b[(t + ly) * w + x] : 0.0f;
        __syncthreads();

        for (unsigned int i = 0; i < GROUP_SIZE_X; ++i) {
            s += tile_a[ly][i] * tile_b[i][lx];
        }
        __syncthreads();
    }

    if (x < w && y < h) {
        c[y * w + x] = s;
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
