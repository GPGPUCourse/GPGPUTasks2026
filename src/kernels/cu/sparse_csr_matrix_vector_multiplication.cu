#include <libgpu/context.h>
#include <libgpu/work_size.h>
#include <libgpu/shared_device_buffer.h>

#include <libgpu/cuda/cu/common.cu>

#include "helpers/rassert.cu"
#include "../defines.h"

__global__ void sparse_csr_matrix_vector_multiplication(
    const unsigned int* csr_row_offsets_gpu,
    const unsigned int* csr_columns_gpu,
    const unsigned int* csr_values_gpu,
    const unsigned int* vector_values_gpu,
          unsigned int* output_vector_values_gpu,
    unsigned int nrows)
{
    const unsigned int row = blockIdx.x;
    if (row >= nrows) {
        return;
    }

    __shared__ unsigned int row_sum;
    if (threadIdx.x == 0) {
        row_sum = 0;
    }
    __syncthreads();

    const unsigned int row_from = csr_row_offsets_gpu[row];
    const unsigned int row_to = csr_row_offsets_gpu[row + 1];
    unsigned int local_sum = 0;
    for (unsigned int i = row_from + threadIdx.x; i < row_to; i += blockDim.x) {
        local_sum += csr_values_gpu[i] * vector_values_gpu[csr_columns_gpu[i]];
    }
    atomicAdd(&row_sum, local_sum);
    __syncthreads();

    if (threadIdx.x == 0) {
        output_vector_values_gpu[row] = row_sum;
    }
}

namespace cuda {
void sparse_csr_matrix_vector_multiplication(const gpu::WorkSize &workSize,
    const gpu::gpu_mem_32u &csr_row_offsets, const gpu::gpu_mem_32u &csr_columns, const gpu::gpu_mem_32u &csr_values,
    const gpu::gpu_mem_32u &vector_values, gpu::gpu_mem_32u &output_vector_values, unsigned int nrows)
{
    gpu::Context context;
    rassert(context.type() == gpu::Context::TypeCUDA, 34523543124312, context.type());
    cudaStream_t stream = context.cudaStream();
    ::sparse_csr_matrix_vector_multiplication<<<workSize.cuGridSize(), workSize.cuBlockSize(), 0, stream>>>(
        csr_row_offsets.cuptr(), csr_columns.cuptr(), csr_values.cuptr(),
        vector_values.cuptr(), output_vector_values.cuptr(), nrows);
    CUDA_CHECK_KERNEL(stream);
}
} // namespace cuda
