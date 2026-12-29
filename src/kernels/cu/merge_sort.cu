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
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n) {
        return;
    }

    int block_index = i / sorted_k;
    bool is_first = (block_index % 2 == 0);

    int local_index = i % sorted_k;
    int local_element = input_data[i];

    int offset = is_first ? (block_index + 1) * sorted_k : (block_index - 1) * sorted_k;

    int l = -1;
    int r = sorted_k;
    while (l < r - 1) {
        int m = (l + r) >> 1;
        if (offset + m < n && input_data[offset + m] < (local_element + !is_first)) {
            l = m;
        } else {
            r = m;
        }
    }

    output_data[(block_index - !is_first) * sorted_k + local_index + r] = local_element;
    return;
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
