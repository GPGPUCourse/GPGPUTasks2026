#include <libbase/fast_random.h>
#include <libbase/stats.h>
#include <libbase/timer.h>
#include <libgpu/vulkan/engine.h>
#include <libutils/misc.h>

#include "kernels/defines.h"
#include "kernels/kernels.h"

#include <algorithm>
#include <limits>
#include <vector>

namespace {

const gpu::gpu_mem_32u& mergeSort(ocl::KernelSource& sort_blocks, ocl::KernelSource& merge,
    const gpu::gpu_mem_32u& input, gpu::gpu_mem_32u& first, gpu::gpu_mem_32u& second, unsigned int n)
{
    static_assert(GROUP_SIZE % MERGE_KEYS_PER_ITEM == 0);
    if (n <= 1)
        return input;

    const gpu::WorkSize block_work(GROUP_SIZE, n);
    if (n <= GROUP_SIZE) {
        sort_blocks.exec(block_work, input, first, n);
        return first;
    }

    sort_blocks.execAsynchronized(block_work, input, first, n);
    const gpu::WorkSize merge_work(GROUP_SIZE, div_ceil<size_t>(n, MERGE_KEYS_PER_ITEM));
    auto* src = &first;
    auto* dst = &second;
    for (unsigned int width = GROUP_SIZE; ; width *= 2) {
        if (width >= n - width) {
            merge.exec(merge_work, *src, *dst, width, n);
            return *dst;
        }
        merge.execAsynchronized(merge_work, *src, *dst, width, n);
        std::swap(src, dst);
    }
}

void checkResult(const gpu::gpu_mem_32u& buffer, const std::vector<unsigned int>& expected)
{
    std::vector<unsigned int> chunk(std::min<size_t>(expected.size(), 1024 * 1024));
    for (size_t start = 0; start < expected.size(); start += chunk.size()) {
        const size_t count = std::min(chunk.size(), expected.size() - start);
        buffer.readN(chunk.data(), count, start);
        for (size_t i = 0; i < count; ++i)
            rassert(chunk[i] == expected[start + i], 566324523452323, start + i, expected[start + i], chunk[i]);
    }
}

void run(int argc, char** argv)
{
    gpu::Device device = gpu::chooseGPUDevice(gpu::selectAllDevices(ALL_GPUS, true), argc, argv);
    gpu::Context context = activateContext(device, gpu::Context::TypeOpenCL);
    ocl::KernelSource sort_blocks(ocl::getMergeSort(), "sort_blocks");
    ocl::KernelSource merge(ocl::getMergeSort());

    FastRandom r;

    constexpr unsigned int n = 100 * 1000 * 1000;
    constexpr int min_value = 1;
    constexpr int max_value = std::numeric_limits<int>::max() - 1;
    std::vector<unsigned int> as(n, 0);
    for (size_t i = 0; i < n; ++i) {
        as[i] = r.next(min_value, max_value);
    }
    std::cout << "n=" << n << " values in range [" << min_value << "; " << max_value << "]" << std::endl;

    {
        // убедимся что в массиве есть хотя бы несколько повторяющихся значений
        size_t force_duplicates_attempts = 3;
        bool all_attempts_missed = true;
        for (size_t k = 0; k < force_duplicates_attempts; ++k) {
            size_t i = r.next(0, n - 1);
            size_t j = r.next(0, n - 1);
            if (i != j) {
                as[j] = as[i];
                all_attempts_missed = false;
            }
        }
        rassert(!all_attempts_missed, 4353245123412);
    }

    const double memory_size_gb = sizeof(unsigned int) * 2.0 * n / (1024.0 * 1024.0 * 1024.0);
    std::vector<unsigned int> sorted = as;
    {
        std::cout << "sorting on CPU..." << std::endl;
        timer t;
        std::sort(sorted.begin(), sorted.end());
        double elapsed = t.elapsed();
        std::cout << "CPU std::sort finished in " << elapsed << " sec" << std::endl;
        std::cout << "CPU std::sort effective RAM bandwidth: " << memory_size_gb / elapsed << " GB/s (" << n / 1e6 / elapsed << " uint millions/s)" << std::endl;
    }

    gpu::gpu_mem_32u input_gpu(n), first_gpu(n), second_gpu(n);
    input_gpu.writeN(as.data(), n);
    sort_blocks.precompile();
    merge.precompile();

    std::vector<double> times;
    const gpu::gpu_mem_32u* output_gpu = nullptr;
    for (int iter = 0; iter < 10; ++iter) {
        timer t;
        output_gpu = &mergeSort(sort_blocks, merge, input_gpu, first_gpu, second_gpu, n);
        times.push_back(t.elapsed());
    }
    std::cout << "GPU merge-sort times (in seconds) - " << stats::valuesStatsLine(times) << std::endl;

    std::cout << "GPU merge-sort median effective VRAM bandwidth: " << memory_size_gb / stats::median(times) << " GB/s (" << n / 1e6 / stats::median(times) << " uint millions/s)" << std::endl;

    checkResult(*output_gpu, sorted);
    checkResult(input_gpu, as);
    std::cout << "Merge sort verified, input unchanged" << std::endl;
}

}

int main(int argc, char** argv)
{
    int exit_code = 0;
    try {
        run(argc, argv);
    } catch (std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        if (e.what() != DEVICE_NOT_SUPPORT_API)
            exit_code = 1;
    }

    // we need to gracefully clear Vulkan context before it is too late (otherwise we encounter segfault on some systems)
    avk2::InstanceContext::clearGlobalInstanceContext();

    return exit_code;
}
