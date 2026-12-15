#ifdef __CLION_IDE__
#include <libgpu/opencl/cl/clion_defines.cl> // This file helps CLion IDE to know what additional functions exists in OpenCL's extended C99
#endif

#include "../defines.h"

__attribute__((reqd_work_group_size(GROUP_SIZE, 1, 1)))
__kernel void sparse_csr_matrix_vector_multiplication(
    __global const uint* row_offsets,
    __global const uint* columns,
    __global const uint* values,
    __global const uint* vector_values,
    __global uint* output,
    uint nrows,
    uint threads_per_row)
{
    const uint row = get_global_id(0) / threads_per_row;
    const uint tid = get_local_id(0);
    const uint lane = tid & (threads_per_row - 1);
    __local uint partial[GROUP_SIZE];

    uint sum = 0;
    if (row < nrows) {
        const size_t begin = row_offsets[row];
        const size_t end = row_offsets[row + 1];
        for (size_t i = begin + lane; i < end; i += threads_per_row)
            sum += values[i] * vector_values[columns[i]];
    }

    // В последней группе потоки за границей матрицы тоже проходят все барьеры.
    partial[tid] = sum;
    for (uint stride = threads_per_row / 2; stride > 0; stride /= 2) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lane < stride)
            partial[tid] += partial[tid + stride];
    }

    if (lane == 0 && row < nrows)
        output[row] = partial[tid];
}
