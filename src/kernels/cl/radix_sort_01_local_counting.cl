#ifdef __CLION_IDE__
#include <libgpu/opencl/cl/clion_defines.cl> // This file helps CLion IDE to know what additional functions exists in OpenCL's extended C99
#endif

#include "helpers/rassert.cl"
#include "../defines.h"

__attribute__((reqd_work_group_size(RADIX_GROUP_SIZE, 1, 1)))
__kernel void radix_sort_01_local_counting(
    __global const uint* keys,
    __global uint* counts,
    uint n,
    uint shift)
{
    const uint lane = get_local_id(0);
    const uint block = get_group_id(0);
    // Несколько копий гистограммы снижают конкуренцию за один счётчик.
    const uint copies = RADIX_GROUP_SIZE / RADIX_BUCKETS;
    __local uint hist[RADIX_GROUP_SIZE];
    hist[lane] = 0;
    barrier(CLK_LOCAL_MEM_FENCE);

    #pragma unroll
    for (uint i = 0; i < RADIX_KEYS_PER_ITEM; ++i) {
        const uint index = block * RADIX_BLOCK_SIZE + i * RADIX_GROUP_SIZE + lane;
        if (index < n) {
            const uint digit = (keys[index] >> shift) & (RADIX_BUCKETS - 1);
            atomic_inc(&hist[digit * copies + lane % copies]);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Сначала разряд, затем блок. Один scan даст смещения и разрядов, и блоков.
    if (lane < RADIX_BUCKETS) {
        uint sum = 0;
        for (uint i = 0; i < copies; ++i)
            sum += hist[lane * copies + i];
        counts[lane * get_num_groups(0) + block] = sum;
    }
}
