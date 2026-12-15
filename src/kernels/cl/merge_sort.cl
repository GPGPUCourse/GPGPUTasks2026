#ifdef __CLION_IDE__
#include <libgpu/opencl/cl/clion_defines.cl> // This file helps CLion IDE to know what additional functions exists in OpenCL's extended C99
#endif

#include "../defines.h"

__attribute__((reqd_work_group_size(GROUP_SIZE, 1, 1)))
__kernel void sort_blocks(
    __global const uint* input_data,
    __global uint* output_data,
    uint n)
{
    const uint lane = get_local_id(0);
    const size_t index = get_global_id(0);
    __local uint blocks[2][GROUP_SIZE];
    __local uint* src = blocks[0];
    __local uint* dst = blocks[1];
    src[lane] = index < n ? input_data[index] : 0xffffffffu;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint width = 1; width < GROUP_SIZE; width *= 2) {
        const uint base = lane / (2 * width) * (2 * width);
        const bool from_right = (lane & width) != 0;
        const uint opposite = base + (from_right ? 0 : width);
        const uint key = src[lane];
        uint lo = 0;
        uint hi = width;
        while (lo < hi) {
            const uint mid = lo + (hi - lo) / 2;
            const uint other = src[opposite + mid];
            // При равенстве ключи из левой серии идут первыми.
            if (other < key || (from_right && other == key))
                lo = mid + 1;
            else
                hi = mid;
        }
        dst[base + lane % width + lo] = key;
        barrier(CLK_LOCAL_MEM_FENCE);
        __local uint* tmp = src;
        src = dst;
        dst = tmp;
    }

    if (index < n)
        output_data[index] = src[lane];
}

__attribute__((reqd_work_group_size(GROUP_SIZE, 1, 1)))
__kernel void merge_sort(
    __global const uint* input_data,
    __global uint* output_data,
    uint width,
    uint n)
{
    const size_t index = get_global_id(0) * MERGE_KEYS_PER_ITEM;
    if (index >= n)
        return;

    const uint begin = (((uint)index / width) & ~1u) * width;
    const uint left_size = min(width, n - begin);
    const uint right_size = min(width, n - begin - left_size);
    const __global uint* left = input_data + begin;
    const __global uint* right = left + left_size;
    const uint rank = (uint)index - begin;

    // Merge Path. Находим, сколько ключей из левой серии предшествуют нашей позиции.
    uint lo = rank > right_size ? rank - right_size : 0;
    uint hi = min(rank, left_size);
    while (lo < hi) {
        const uint mid = lo + (hi - lo) / 2;
        if (left[mid] <= right[rank - mid - 1])
            lo = mid + 1;
        else
            hi = mid;
    }

    uint a = lo;
    uint b = rank - lo;
    const uint count = min((uint)MERGE_KEYS_PER_ITEM, left_size + right_size - rank);
    for (uint i = 0; i < count; ++i) {
        if (a < left_size && (b == right_size || left[a] <= right[b]))
            output_data[index + i] = left[a++];
        else
            output_data[index + i] = right[b++];
    }
}
