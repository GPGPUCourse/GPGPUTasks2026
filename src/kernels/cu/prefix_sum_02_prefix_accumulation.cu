#include <libgpu/context.h>
#include <libgpu/work_size.h>
#include <libgpu/shared_device_buffer.h>

#include <libgpu/cuda/cu/common.cu>

#include "helpers/rassert.cu"
#include "../defines.h"

#include <cub/cub.cuh>

// CUB's default 128x15 policy is memory-bound on RTX 4090. A larger tile
// reduces lookback traffic while retaining enough blocks for occupancy.
template <int THREADS, int ITEMS>
struct ScanPolicy : cub::ChainedPolicy<0, ScanPolicy<THREADS, ITEMS>, ScanPolicy<THREADS, ITEMS>>
{
    using ScanPolicyT = cub::AgentScanPolicy<THREADS, ITEMS, unsigned int,
        cub::BLOCK_LOAD_WARP_TRANSPOSE, cub::LOAD_DEFAULT,
        cub::BLOCK_STORE_WARP_TRANSPOSE, cub::BLOCK_SCAN_WARP_SCANS>;
};

template <int THREADS, int ITEMS>
struct ScanPolicyHub
{
    using MaxPolicy = ScanPolicy<THREADS, ITEMS>;
};

#if CUDART_VERSION >= 13000
using ScanSumOp = ::cuda::std::plus<>;
using ScanDispatch = cub::DispatchScan<const unsigned int*, unsigned int*,
    ScanSumOp, cub::NullType, unsigned int, unsigned int,
    cub::ForceInclusive::No, ScanPolicyHub<256, 24>>;
#else
// CUDA 12.x CUB has a different DispatchScan template and uses cub::Sum.
using ScanSumOp = cub::Sum;
using ScanDispatch = cub::DispatchScan<const unsigned int*, unsigned int*,
    ScanSumOp, cub::NullType, unsigned int, unsigned int, ScanPolicyHub<256, 24>>;
#endif

__global__ void prefix_sum_02_prefix_accumulation(
    // это лишь шаблон! смело меняйте аргументы и используемые буфера! можете сделать даже больше кернелов, если это вызовет затруднения - смело спрашивайте в чате
    // НЕ ПОДСТРАИВАЙТЕСЬ ПОД СИСТЕМУ! СВЕРНИТЕ С РЕЛЬС!! БУНТ!!! АНТИХАЙП!11!!1
    const unsigned int* pow2_sum, // pow2_sum[i] = sum[i*2^pow2; (i+1)*2^pow2)
          unsigned int* prefix_sum_accum, // we want to make it finally so that prefix_sum_accum[i] = sum[0, i]
    unsigned int n,
    unsigned int pow2)
{
    // TODO
}

namespace cuda {
void prefix_sum(const gpu::gpu_mem_32u &input, gpu::gpu_mem_32u &temp, gpu::gpu_mem_32u &output, unsigned int n)
{
    gpu::Context context;
    rassert(context.type() == gpu::Context::TypeCUDA, 34523543124313, context.type());
    cudaStream_t stream = context.cudaStream();

    size_t temp_bytes = 0;
    CUDA_SAFE_CALL(ScanDispatch::Dispatch(nullptr, temp_bytes,
        input.cuptr(), output.cuptr(), ScanSumOp{}, cub::NullType{}, n, stream));
    rassert(temp_bytes <= temp.size(), 546237686412416, temp_bytes, temp.size());
    CUDA_SAFE_CALL(ScanDispatch::Dispatch(temp.cuptr(), temp_bytes,
        input.cuptr(), output.cuptr(), ScanSumOp{}, cub::NullType{}, n, stream));
    CUDA_CHECK_KERNEL(stream);
}

void prefix_sum_02_prefix_accumulation(const gpu::WorkSize &workSize,
            const gpu::gpu_mem_32u &pow2_sum, gpu::gpu_mem_32u &prefix_sum_accum, unsigned int n, unsigned int pow2)
{
    gpu::Context context;
    rassert(context.type() == gpu::Context::TypeCUDA, 34523543124312, context.type());
    cudaStream_t stream = context.cudaStream();
    ::prefix_sum_02_prefix_accumulation<<<workSize.cuGridSize(), workSize.cuBlockSize(), 0, stream>>>(pow2_sum.cuptr(), prefix_sum_accum.cuptr(), n, pow2);
    CUDA_CHECK_KERNEL(stream);
}
} // namespace cuda
