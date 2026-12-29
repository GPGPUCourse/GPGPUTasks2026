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
    constexpr unsigned int TILE = 32;
    constexpr unsigned int ROWS_PER_THREAD = 4;
    __shared__ float tile_a[TILE][TILE + 1];
    __shared__ float tile_b[TILE][TILE + 1];

    const unsigned int block_row = blockIdx.y * TILE;
    const unsigned int block_col = blockIdx.x * TILE;
    const unsigned int x = block_col + threadIdx.x;
    float acc[ROWS_PER_THREAD] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (unsigned int k0 = 0; k0 < k; k0 += TILE) {
        #pragma unroll
        for (unsigned int r = 0; r < ROWS_PER_THREAD; ++r) {
            unsigned int row = block_row + threadIdx.y + r * blockDim.y;
            unsigned int a_col = k0 + threadIdx.x;
            unsigned int b_row = k0 + threadIdx.y + r * blockDim.y;
            tile_a[threadIdx.y + r * blockDim.y][threadIdx.x] =
                (row < h && a_col < k) ? a[row * k + a_col] : 0.0f;
            tile_b[threadIdx.y + r * blockDim.y][threadIdx.x] =
                (b_row < k && x < w) ? b[b_row * w + x] : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (unsigned int r = 0; r < ROWS_PER_THREAD; ++r) {
            #pragma unroll
            for (unsigned int ki = 0; ki < TILE; ++ki) {
                acc[r] = fmaf(tile_a[threadIdx.y + r * blockDim.y][ki],
                              tile_b[ki][threadIdx.x], acc[r]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (unsigned int r = 0; r < ROWS_PER_THREAD; ++r) {
        unsigned int y = block_row + threadIdx.y + r * blockDim.y;
        if (x < w && y < h) {
            c[y * w + x] = acc[r];
        }
    }
}

namespace cuda {
void matrix_multiply_via_local_memory(const gpu::WorkSize &workSize,
            const gpu::gpu_mem_32f &a, const gpu::gpu_mem_32f &b, gpu::gpu_mem_32f &c, unsigned int w, unsigned int h, unsigned int k)
{
    gpu::Context context;
    rassert(context.type() == gpu::Context::TypeCUDA, 34523543124312, context.type());
    cudaStream_t stream = context.cudaStream();
    dim3 grid((w + 31) / 32, (h + 31) / 32);
    ::matrix_multiply_via_local_memory<<<grid, workSize.cuBlockSize(), 0, stream>>>(a.cuptr(), b.cuptr(), c.cuptr(), w, h, k);
    CUDA_CHECK_KERNEL(stream);
}
} // namespace cuda
