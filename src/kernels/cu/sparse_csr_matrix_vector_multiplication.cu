#include <libgpu/context.h>
#include <libgpu/work_size.h>
#include <libgpu/shared_device_buffer.h>

#include <libgpu/cuda/cu/common.cu>

#include "helpers/rassert.cu"
#include "../defines.h"

__global__ void sparse_csr_matrix_vector_multiplication(
    const unsigned int num_rows,
    const unsigned int* __restrict__ row_offset,
    const unsigned int* __restrict__ col_idx,
    const unsigned int* __restrict__ values,
    const unsigned int* __restrict__ x,
    unsigned int* __restrict__ y)
{
    const unsigned int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= num_rows) return;

    unsigned int sum = 0;
    const unsigned int start = row_offset[idx];
    const unsigned int end = row_offset[idx + 1];

    for (unsigned int j = start; j < end; ++j) {
        sum += values[j] * x[col_idx[j]];
    }

    y[idx] = sum;
}

namespace cuda {
void sparse_csr_matrix_vector_multiplication(
    const gpu::WorkSize &workSize, unsigned int num_rows,
    const gpu::gpu_mem_32u &row_offsets, const gpu::gpu_mem_32u &columns, const gpu::gpu_mem_32u &values,
    const gpu::gpu_mem_32u &x, gpu::gpu_mem_32u &y)
{
    gpu::Context context;
    rassert(context.type() == gpu::Context::TypeCUDA, 34523543124312, context.type());
    cudaStream_t stream = context.cudaStream();
    ::sparse_csr_matrix_vector_multiplication<<<workSize.cuGridSize(), workSize.cuBlockSize(), 0, stream>>>(
        num_rows, row_offsets.cuptr(), columns.cuptr(), values.cuptr(), x.cuptr(), y.cuptr());
    CUDA_CHECK_KERNEL_SYNC(stream);
}
} // namespace cuda
