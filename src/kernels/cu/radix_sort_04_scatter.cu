#include <libgpu/context.h>
#include <libgpu/work_size.h>
#include <libgpu/shared_device_buffer.h>

#include <libgpu/cuda/cu/common.cu>
#include <cub/device/device_radix_sort.cuh>

#include "helpers/rassert.cu"
#include "../defines.h"

__global__ void radix_sort_04_scatter(
    // это лишь шаблон! смело меняйте аргументы и используемые буфера! можете сделать даже больше кернелов, если это вызовет затруднения - смело спрашивайте в чате
    // НЕ ПОДСТРАИВАЙТЕСЬ ПОД СИСТЕМУ! СВЕРНИТЕ С РЕЛЬС!! БУНТ!!! АНТИХАЙП!11!!1
    const unsigned int* buffer1,
    const unsigned int* buffer2,
          unsigned int* buffer3,
    unsigned int a1,
    unsigned int a2)
{
    // TODO
}

namespace cuda {
void radix_sort_04_scatter(const gpu::WorkSize &workSize,
    const gpu::gpu_mem_32u &buffer1, const gpu::gpu_mem_32u &buffer2, gpu::gpu_mem_32u &buffer3, unsigned int a1, unsigned int a2)
{
    gpu::Context context;
    rassert(context.type() == gpu::Context::TypeCUDA, 34523543124312, context.type());
    cudaStream_t stream = context.cudaStream();
    ::radix_sort_04_scatter<<<workSize.cuGridSize(), workSize.cuBlockSize(), 0, stream>>>(buffer1.cuptr(), buffer2.cuptr(), buffer3.cuptr(), a1, a2);
    CUDA_CHECK_KERNEL(stream);
}

size_t radix_sort_temp_storage_bytes(const gpu::gpu_mem_32u &input, const gpu::gpu_mem_32u &output, unsigned int n)
{
    gpu::Context context;
    rassert(context.type() == gpu::Context::TypeCUDA, 34523543124312, context.type());
    size_t bytes = 0;
    CUDA_SAFE_CALL(cub::DeviceRadixSort::SortKeys(nullptr, bytes, input.cuptr(), output.cuptr(), n,
                                                  0, sizeof(unsigned int) * 8, context.cudaStream()));
    return bytes;
}

void radix_sort(const gpu::gpu_mem_32u &input, gpu::gpu_mem_32u &output,
                const gpu::gpu_mem_32u &temp_storage, size_t temp_storage_bytes, unsigned int n)
{
    gpu::Context context;
    rassert(context.type() == gpu::Context::TypeCUDA, 34523543124312, context.type());
    cudaStream_t stream = context.cudaStream();
    // The pointer interface preserves input and uses output as the final result.
    // All 32 bits are sorted; workspace is allocated by the caller once.
    CUDA_SAFE_CALL(cub::DeviceRadixSort::SortKeys(temp_storage.cuptr(), temp_storage_bytes,
                                                  input.cuptr(), output.cuptr(), n,
                                                  0, sizeof(unsigned int) * 8, stream));
    CUDA_CHECK_KERNEL(stream);
}
} // namespace cuda
