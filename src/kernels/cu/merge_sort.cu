#include <libgpu/context.h>
#include <libgpu/work_size.h>
#include <libgpu/shared_device_buffer.h>

#include <libgpu/cuda/cu/common.cu>

#include "helpers/rassert.cu"
#include "../defines.h"

__global__ void merge_sort(
    const unsigned int* input_data,
          unsigned int* output_data,
                   int  sorted_k,
                   int  n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i >= n) {
        return;
    }

    int subarray_number = int(i / sorted_k);
    int binary_search_start = 0;
    int output_start = 0;
    bool is_left = (subarray_number % 2 == 0);
    if (is_left) {
        binary_search_start = min((subarray_number + 1) * sorted_k, n);
        output_start = subarray_number * sorted_k;
    } else {
        binary_search_start = (subarray_number - 1) * sorted_k;
        output_start = (subarray_number - 1) * sorted_k;
    }
    int binary_search_end = min(binary_search_start + sorted_k, n);

    int goal = input_data[i];
    int l = binary_search_start - 1;
    int r = binary_search_end;

    // BINPOISK
    while (l < r - 1) {
        int m = (l + r) / 2;
        int x = input_data[m];
        if (is_left ? (x < goal) : (x <= goal)) {
            l = m;
        } else {
            r = m;
        }
    }

    int binary_search_result = r - binary_search_start;

    output_data[output_start + i % sorted_k + binary_search_result] = input_data[i];

}

namespace cuda {
void merge_sort(const gpu::WorkSize &workSize,
            const gpu::gpu_mem_32u &input_data, gpu::gpu_mem_32u &output_data, int sorted_k, int n)
{
    gpu::Context context;
    rassert(context.type() == gpu::Context::TypeCUDA, 34523543124312, context.type());
    cudaStream_t stream = context.cudaStream();
    ::merge_sort<<<workSize.cuGridSize(), workSize.cuBlockSize(), 0, stream>>>(input_data.cuptr(), output_data.cuptr(), sorted_k, n);
    CUDA_CHECK_KERNEL(stream);
}
} // namespace cuda
