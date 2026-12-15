#ifdef __CLION_IDE__
#include <libgpu/opencl/cl/clion_defines.cl> // This file helps CLion IDE to know what additional functions exists in OpenCL's extended C99
#endif

#include "helpers/rassert.cl"
#include "../defines.h"

__attribute__((reqd_work_group_size(GROUP_SIZE, 1, 1)))
__kernel void radix_sort_02_global_prefixes_scan_sum_reduction(
    __global uint* values,
    __global uint* block_sums,
    uint n)
{
    const uint lane = get_local_id(0);
    const uint index = get_group_id(0) * RADIX_SCAN_BLOCK_SIZE + lane;
    __local uint tree[RADIX_SCAN_BLOCK_SIZE];
    tree[lane] = index < n ? values[index] : 0;
    tree[lane + GROUP_SIZE] = index + GROUP_SIZE < n ? values[index + GROUP_SIZE] : 0;

    // Scan Блэллока. На подъёме собираем суммы поддеревьев.
    for (uint stride = 1; stride < RADIX_SCAN_BLOCK_SIZE; stride *= 2) {
        barrier(CLK_LOCAL_MEM_FENCE);
        const uint right = (lane + 1) * 2 * stride - 1;
        if (right < RADIX_SCAN_BLOCK_SIZE)
            tree[right] += tree[right - stride];
    }
    if (lane == 0) {
        block_sums[get_group_id(0)] = tree[RADIX_SCAN_BLOCK_SIZE - 1];
        tree[RADIX_SCAN_BLOCK_SIZE - 1] = 0;
    }

    // На спуске передаём каждому поддереву сумму всех элементов слева от него.
    for (uint stride = GROUP_SIZE; stride > 0; stride /= 2) {
        barrier(CLK_LOCAL_MEM_FENCE);
        const uint right = (lane + 1) * 2 * stride - 1;
        if (right < RADIX_SCAN_BLOCK_SIZE) {
            const uint left_sum = tree[right - stride];
            tree[right - stride] = tree[right];
            tree[right] += left_sum;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (index < n)
        values[index] = tree[lane];
    if (index + GROUP_SIZE < n)
        values[index + GROUP_SIZE] = tree[lane + GROUP_SIZE];
}
