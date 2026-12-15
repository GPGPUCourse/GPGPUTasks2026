#ifdef __CLION_IDE__
#include <libgpu/opencl/cl/clion_defines.cl> // This file helps CLion IDE to know what additional functions exists in OpenCL's extended C99
#endif

#include "helpers/rassert.cl"
#include "../defines.h"

// В блоке менее 2^16 ключей. Счётчики цифр d и d + 8 можно складывать
// одним uint без переноса из младшей половины в старшую.
#define DIGIT_PAIRS (RADIX_BUCKETS / 2)
// Дополнительное слово на каждые 32 элемента уменьшает конфликты банков
// при чтении последовательных отрезков разными потоками.
#define PADDED(i) ((i) + (i) / 32)

inline uint counter_index(uint digit, uint lane)
{
    return PADDED((digit % DIGIT_PAIRS) * RADIX_GROUP_SIZE + lane);
}

inline uint counter_shift(uint digit)
{
    return (digit / DIGIT_PAIRS) * 16;
}

inline uint read_counter(uint packed, uint digit)
{
    return (packed >> counter_shift(digit)) & 0xffffu;
}

__attribute__((reqd_work_group_size(RADIX_GROUP_SIZE, 1, 1)))
__kernel void radix_sort_04_scatter(
    __global const uint* keys,
    __global const uint* offsets,
    __global uint* output,
    uint n,
    uint shift)
{
    const uint lane = get_local_id(0);
    const uint block = get_group_id(0);
    const uint begin = block * RADIX_BLOCK_SIZE;
    __local uint exchange[PADDED(RADIX_BLOCK_SIZE)];
    __local uint counters[PADDED(DIGIT_PAIRS * RADIX_GROUP_SIZE)];
    __local uint scan[2][RADIX_GROUP_SIZE];
    __local uint base[RADIX_BUCKETS];

    // Соседние потоки читают соседние ключи. Дополнение последнего блока
    // имеет максимальную цифру и при устойчивой перестановке останется в конце.
    #pragma unroll
    for (uint i = 0; i < RADIX_KEYS_PER_ITEM; ++i) {
        const uint pos = i * RADIX_GROUP_SIZE + lane;
        exchange[PADDED(pos)] = begin + pos < n ? keys[begin + pos] : 0xffffffffu;
    }
    #pragma unroll
    for (uint d = 0; d < DIGIT_PAIRS; ++d)
        counters[counter_index(d, lane)] = 0;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Каждый поток обрабатывает непрерывный отрезок в исходном порядке.
    // Свой столбец счётчиков он обновляет без атомарных операций.
    uint values[RADIX_KEYS_PER_ITEM];
    uint ranks[RADIX_KEYS_PER_ITEM];
    #pragma unroll
    for (uint i = 0; i < RADIX_KEYS_PER_ITEM; ++i) {
        values[i] = exchange[PADDED(lane * RADIX_KEYS_PER_ITEM + i)];
        const uint digit = (values[i] >> shift) & (RADIX_BUCKETS - 1);
        const uint index = counter_index(digit, lane);
        const uint count = counters[index];
        ranks[i] = read_counter(count, digit);
        counters[index] = count + (1u << counter_shift(digit));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Сканируем таблицу в порядке (цифра, поток). Каждый поток суммирует
    // отрезок таблицы, затем вся группа параллельно сканирует суммы отрезков.
    const uint start = lane * DIGIT_PAIRS;
    uint sum = 0;
    #pragma unroll
    for (uint i = 0; i < DIGIT_PAIRS; ++i)
        sum += counters[PADDED(start + i)];

    uint row = 0;
    scan[row][lane] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    #pragma unroll
    for (uint stride = 1; stride < RADIX_GROUP_SIZE; stride *= 2) {
        if (lane >= stride)
            sum += scan[row][lane - stride];
        row ^= 1;
        scan[row][lane] = sum;
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Цифры 8..15 идут после всех ключей с цифрами 0..7.
    uint prefix = scan[row][RADIX_GROUP_SIZE - 1] << 16;
    if (lane > 0)
        prefix += scan[row][lane - 1];
    #pragma unroll
    for (uint i = 0; i < DIGIT_PAIRS; ++i) {
        const uint index = PADDED(start + i);
        const uint count = counters[index];
        counters[index] = prefix;
        prefix += count;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lane < RADIX_BUCKETS) {
        const uint first = counters[counter_index(lane, 0)];
        const uint local_start = read_counter(first, lane);
        base[lane] = offsets[lane * get_num_groups(0) + block] - local_start;
    }
    #pragma unroll
    for (uint i = 0; i < RADIX_KEYS_PER_ITEM; ++i) {
        const uint digit = (values[i] >> shift) & (RADIX_BUCKETS - 1);
        const uint packed = counters[counter_index(digit, lane)];
        const uint pos = read_counter(packed, digit) + ranks[i];
        rassert(pos < RADIX_BLOCK_SIZE, 4521801);
        exchange[PADDED(pos)] = values[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // После локальной перестановки ключи одной цифры записываются подряд.
    #pragma unroll
    for (uint i = 0; i < RADIX_KEYS_PER_ITEM; ++i) {
        const uint pos = i * RADIX_GROUP_SIZE + lane;
        if (begin + pos < n) {
            const uint value = exchange[PADDED(pos)];
            const uint digit = (value >> shift) & (RADIX_BUCKETS - 1);
            rassert(base[digit] + pos < n, 4521802);
            output[base[digit] + pos] = value;
        }
    }
}
