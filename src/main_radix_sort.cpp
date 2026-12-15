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

class RadixSort {
public:
    explicit RadixSort(size_t n)
        : n_(narrow_cast<unsigned int>(n))
        , blocks_(div_ceil<size_t>(n, RADIX_BLOCK_SIZE))
        , scratch_(n)
    {
        // Нижний уровень хранит гистограммы, каждый следующий - суммы блоков.
        size_t size = blocks_ * RADIX_BUCKETS;
        levels_.emplace_back(size);
        while (size > 1) {
            size = div_ceil<size_t>(size, RADIX_SCAN_BLOCK_SIZE);
            levels_.emplace_back(size);
        }

        count_.precompile();
        scan_.precompile();
        accumulate_.precompile();
        scatter_.precompile();
    }

    void sort(const gpu::gpu_mem_32u& input, gpu::gpu_mem_32u& output)
    {
        rassert(input.number() == n_ && output.number() == n_, 52683410);
        if (n_ == 0)
            return;

        constexpr unsigned int passes = 32 / RADIX_BITS;
        static_assert(32 % RADIX_BITS == 0 && passes % 2 == 0);
        const gpu::WorkSize work(RADIX_GROUP_SIZE, blocks_ * RADIX_GROUP_SIZE);
        const gpu::gpu_mem_32u* src = &input;
        for (unsigned int pass = 0; pass < passes; ++pass) {
            const unsigned int shift = pass * RADIX_BITS;
            // Чередуем два буфера, чтобы сохранить вход для следующего запуска.
            auto& dst = pass % 2 == 0 ? scratch_ : output;
            count_.execAsynchronized(work, *src, levels_[0], n_, shift);
            scanHistogram();

            // Очередь OpenCL выполняет команды по порядку. Ждём только последний проход.
            if (pass + 1 == passes)
                scatter_.exec(work, *src, levels_[0], dst, n_, shift);
            else
                scatter_.execAsynchronized(work, *src, levels_[0], dst, n_, shift);
            src = &dst;
        }
    }

private:
    void scanHistogram()
    {
        for (size_t i = 0; i + 1 < levels_.size(); ++i) {
            const unsigned int size = levels_[i].number();
            const gpu::WorkSize work(GROUP_SIZE, levels_[i + 1].number() * GROUP_SIZE);
            scan_.execAsynchronized(work, levels_[i], levels_[i + 1], size);
        }

        // Верхний scan уже охватывает весь свой уровень одной рабочей группой.
        for (size_t i = levels_.size() - 2; i > 0; --i) {
            const unsigned int size = levels_[i - 1].number();
            accumulate_.execAsynchronized(gpu::WorkSize(GROUP_SIZE, size), levels_[i - 1], levels_[i], size);
        }
    }

    const unsigned int n_;
    const size_t blocks_;
    gpu::gpu_mem_32u scratch_;
    std::vector<gpu::gpu_mem_32u> levels_;
    ocl::KernelSource count_ { ocl::getRadixSort01LocalCounting() };
    ocl::KernelSource scan_ { ocl::getRadixSort02GlobalPrefixesScanSumReduction() };
    ocl::KernelSource accumulate_ { ocl::getRadixSort03GlobalPrefixesScanAccumulation() };
    ocl::KernelSource scatter_ { ocl::getRadixSort04Scatter() };
};

void checkResult(const gpu::gpu_mem_32u& buffer, const std::vector<unsigned int>& expected)
{
    // Проверяем по частям, чтобы не хранить ещё одну полную копию на CPU.
    std::vector<unsigned int> chunk(std::min<size_t>(expected.size(), 1024 * 1024));
    for (size_t start = 0; start < expected.size(); start += chunk.size()) {
        const size_t count = std::min(chunk.size(), expected.size() - start);
        buffer.readN(chunk.data(), count, start);
        for (size_t i = 0; i < count; ++i)
            rassert(chunk[i] == expected[start + i], 566324523452323, start + i, expected[start + i], chunk[i]);
    }
}

void checkSmallCases()
{
    auto check = [](const std::vector<unsigned int>& keys) {
        gpu::gpu_mem_32u input(keys.size()), output(keys.size());
        input.writeN(keys.data(), keys.size());
        RadixSort sorter(keys.size());
        sorter.sort(input, output);
        auto expected = keys;
        std::sort(expected.begin(), expected.end());
        checkResult(output, expected);
        checkResult(input, keys);
    };

    check({});
    check({ 42 });
    check({ 0xffffffffu, 0, 0x80000000u, 7, 0x7fffffffu, 7, 0xffffffffu });
    check(std::vector<unsigned int>(RADIX_BLOCK_SIZE + 1, 0xffffffffu));
    // Ещё один ключ за границей, где гистограмма помещается в одну группу scan.
    std::vector<unsigned int> descending(RADIX_BLOCK_SIZE * RADIX_SCAN_BLOCK_SIZE / RADIX_BUCKETS + 1);
    for (size_t i = 0; i < descending.size(); ++i)
        descending[i] = descending.size() - i;
    check(descending);
}

void run(int argc, char** argv)
{
    gpu::Device device = gpu::chooseGPUDevice(gpu::selectAllDevices(ALL_GPUS, true), argc, argv);
    gpu::Context context = activateContext(device, gpu::Context::TypeOpenCL);
    checkSmallCases();

    FastRandom r;
    const int n = 100 * 1000 * 1000;
    const int max_value = std::numeric_limits<int>::max();
    std::vector<unsigned int> as(n, 0);
    for (size_t i = 0; i < n; ++i) {
        as[i] = r.next(0, max_value);
    }
    std::cout << "n=" << n << " max_value=" << max_value << std::endl;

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

    std::vector<unsigned int> sorted = as;
    {
        std::cout << "sorting on CPU..." << std::endl;
        timer t;
        std::sort(sorted.begin(), sorted.end());
        double elapsed = t.elapsed();
        // Вычисляем достигнутую эффективную пропускную способность видеопамяти (из соображений что мы отработали в один проход - считали массив и сохранили его переупорядоченным)
        double memory_size_gb = sizeof(unsigned int) * 2 * n / 1024.0 / 1024.0 / 1024.0;
        std::cout << "CPU std::sort finished in " << elapsed << " sec" << std::endl;
        std::cout << "CPU std::sort effective RAM bandwidth: " << memory_size_gb / elapsed << " GB/s (" << n / 1e6 / elapsed << " uint millions/s)" << std::endl;
    }

    gpu::gpu_mem_32u input_gpu(n), output_gpu(n);
    input_gpu.writeN(as.data(), n);
    RadixSort sorter(n);

    std::vector<double> times;
    for (int iter = 0; iter < 10; ++iter) {
        timer t;
        sorter.sort(input_gpu, output_gpu);
        times.push_back(t.elapsed());
    }
    std::cout << "GPU radix-sort times (in seconds) - " << stats::valuesStatsLine(times) << std::endl;

    // Вычисляем достигнутую эффективную пропускную способность видеопамяти (из соображений что мы отработали в один проход - считали массив и сохранили его переупорядоченным)
    double memory_size_gb = sizeof(unsigned int) * 2 * n / 1024.0 / 1024.0 / 1024.0;
    std::cout << "GPU radix-sort median effective VRAM bandwidth: " << memory_size_gb / stats::median(times) << " GB/s (" << n / 1e6 / stats::median(times) << " uint millions/s)" << std::endl;

    checkResult(output_gpu, sorted);
    checkResult(input_gpu, as);
    std::cout << "Radix sort verified, input unchanged" << std::endl;
}

} // namespace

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
