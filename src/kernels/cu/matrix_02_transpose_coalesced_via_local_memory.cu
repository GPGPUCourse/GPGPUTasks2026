#include <libgpu/context.h>
#include <libgpu/work_size.h>
#include <libgpu/shared_device_buffer.h>

#include <libgpu/cuda/cu/common.cu>

#include "helpers/rassert.cu"
#include "../defines.h"

__global__ void matrix_transpose_coalesced_via_local_memory(
                       const float* matrix,            // w x h
                             float* transposed_matrix, // h x w
                             unsigned int w,
                             unsigned int h)
{
    constexpr unsigned int TILE = 32;
    __shared__ float tile[TILE][TILE + 1];

    unsigned int x = blockIdx.x * TILE + threadIdx.x;
    unsigned int y = blockIdx.y * TILE + threadIdx.y;
    for (unsigned int i = 0; i < TILE; i += blockDim.y) {
        unsigned int row = y + i;
        if (x < w && row < h) {
            tile[threadIdx.y + i][threadIdx.x] = matrix[row * w + x];
        }
    }
    __syncthreads();

    for (unsigned int i = 0; i < TILE; i += blockDim.y) {
        unsigned int out_row = blockIdx.x * TILE + threadIdx.y + i;
        unsigned int out_col = blockIdx.y * TILE + threadIdx.x;
        if (out_row < w && out_col < h) {
            transposed_matrix[out_row * h + out_col] = tile[threadIdx.x][threadIdx.y + i];
        }
    }
}

namespace cuda {
void matrix_transpose_coalesced_via_local_memory(const gpu::WorkSize &workSize,
            const gpu::gpu_mem_32f &matrix, gpu::gpu_mem_32f &transposed_matrix, unsigned int w, unsigned int h)
{
    gpu::Context context;
    rassert(context.type() == gpu::Context::TypeCUDA, 34523543124312, context.type());
    cudaStream_t stream = context.cudaStream();
    dim3 grid((w + 31) / 32, (h + 31) / 32);
    ::matrix_transpose_coalesced_via_local_memory<<<grid, workSize.cuBlockSize(), 0, stream>>>(matrix.cuptr(), transposed_matrix.cuptr(), w, h);
    CUDA_CHECK_KERNEL(stream);
}
} // namespace cuda
