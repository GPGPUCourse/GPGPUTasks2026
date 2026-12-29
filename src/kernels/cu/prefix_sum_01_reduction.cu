#include <cstdint>

#include <libgpu/context.h>
#include <libgpu/cuda/utils.h>
#include <libgpu/shared_device_buffer.h>

#include "prefix_sum.cuh"

namespace cuda {

static unsigned tileCount(unsigned n)
{
    return n / scan::tileSize + (n % scan::tileSize != 0);
}

size_t prefix_sum_workspace_bytes(unsigned n)
{
    // One tile counter followed by one descriptor per tile.
    return (1 + tileCount(n)) * sizeof(scan::Descriptor);
}

void prefix_sum(const gpu::gpu_mem_32u& input, gpu::gpu_mem_32u& output,
                gpu::shared_device_buffer& workspace, unsigned n)
{
    if (!n) return;
    rassert(input.number() >= n && output.number() >= n, 34523543124312, n);
    rassert(workspace.size() >= prefix_sum_workspace_bytes(n), 34523543124313, n);
    rassert(std::uintptr_t(input.cuptr()) % alignof(uint4) == 0 &&
            std::uintptr_t(output.cuptr()) % alignof(uint4) == 0 &&
            std::uintptr_t(workspace.cuptr()) % alignof(scan::Descriptor) == 0, 34523543124314);

    // Reduction and propagation are fused; only the descriptors need clearing.
    cudaStream_t stream = gpu::Context().cudaStream();
    auto* state = static_cast<scan::Descriptor*>(workspace.cuptr());
    CUDA_SAFE_CALL(cudaMemsetAsync(state, 0, prefix_sum_workspace_bytes(n), stream));
    scan::inclusiveScan<<<tileCount(n), scan::threads, 0, stream>>>(input.cuptr(), output.cuptr(), n, state);
    CUDA_CHECK_KERNEL_SYNC(stream);
}

} // namespace cuda
