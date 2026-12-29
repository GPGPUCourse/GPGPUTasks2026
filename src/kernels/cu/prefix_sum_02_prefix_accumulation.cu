#include <cuda/atomic>

#include "prefix_sum.cuh"

namespace scan {
namespace {

constexpr unsigned fullWarp = 0xffffffffu;
constexpr unsigned warps = threads / 32;
constexpr unsigned stripeSize = 32 * 4;
static_assert(threads % 32 == 0 && warps <= 32);

__device__ unsigned warpScan(unsigned value)
{
    #pragma unroll
    for (unsigned delta = 1; delta < 32; delta *= 2) {
        unsigned left = __shfl_up_sync(fullWarp, value, delta);
        if (threadIdx.x % 32 >= delta) value += left;
    }
    return value;
}

// Decoupled look-back: the first warp publishes the tile sum, then looks
// backwards 32 tiles at a time until it finds a complete inclusive prefix.
__device__ unsigned tileOffset(Descriptor* states, unsigned tile, unsigned sum)
{
    using Atomic = cuda::atomic_ref<Descriptor, cuda::thread_scope_device>;
    constexpr Descriptor partial = 1ull << 32;
    constexpr Descriptor complete = 2ull << 32;
    const unsigned lane = threadIdx.x % 32;

    // Relaxed is sufficient: the status and the data it protects are one word.
    if (lane == 0) {
        Atomic(states[tile]).store((tile == 0 ? complete : partial) | sum, cuda::memory_order_relaxed);
    }
    if (tile == 0) return 0;

    unsigned offset = 0;
    int prev = int(tile) - 1 - int(lane);
    while (true) {
        Descriptor d = prev < 0 ? complete : Atomic(states[prev]).load(cuda::memory_order_relaxed);
        unsigned done = __ballot_sync(fullWarp, d >= complete);
        // Include the nearest complete prefix, ignore all older descriptors.
        // When done == 0, unsigned wraparound selects all 32 lanes.
        unsigned needed = done ^ (done - 1);
        if (__ballot_sync(fullWarp, d == 0) & needed) continue;

        unsigned value = (needed & (1u << lane)) ? unsigned(d) : 0;
#if __CUDA_ARCH__ >= 800
        offset += __reduce_add_sync(fullWarp, value);
#else
        offset += __shfl_sync(fullWarp, warpScan(value), 31);
#endif
        if (done) break;
        prev -= 32;
    }
    if (lane == 0) Atomic(states[tile]).store(complete | (offset + sum), cuda::memory_order_relaxed);
    return offset;
}

__device__ uint4 addOffset(uint4 v, unsigned offset)
{
    return make_uint4(v.x + offset, v.y + offset, v.z + offset, v.w + offset);
}

__device__ uint4 load4(const unsigned* input, unsigned i, unsigned n)
{
    if (i + 3 < n) return *reinterpret_cast<const uint4*>(input + i);
    return make_uint4(i < n ? input[i] : 0, i + 1 < n ? input[i + 1] : 0,
                      i + 2 < n ? input[i + 2] : 0, 0);
}

__device__ void store4(unsigned* output, unsigned i, unsigned n, uint4 v)
{
    if (i + 3 < n) {
        *reinterpret_cast<uint4*>(output + i) = v;
    } else {
        if (i < n) output[i] = v.x;
        if (i + 1 < n) output[i + 1] = v.y;
        if (i + 2 < n) output[i + 2] = v.z;
    }
}

} // namespace

__global__ void inclusiveScan(const unsigned* __restrict__ input, unsigned* __restrict__ output,
                              unsigned n, Descriptor* workspace)
{
    __shared__ unsigned tile;
    __shared__ unsigned warpOffsets[warps];
    const unsigned lane = threadIdx.x % 32;
    const unsigned warp = threadIdx.x / 32;

    // Assign IDs in execution order: no block waits for an unscheduled blockIdx.
    if (threadIdx.x == 0) tile = atomicAdd(workspace, 1ull);
    __syncthreads();

    // Each warp owns consecutive stripes of 32 uint4s. Keep the entire tile
    // in registers until its global offset is known, without a second read.
    const unsigned base = tile * tileSize + 4 * (warp * 32 * vectorsPerThread + lane);
    uint4 data[vectorsPerThread];
    #pragma unroll
    for (unsigned k = 0; k < vectorsPerThread; ++k) {
        data[k] = load4(input, base + stripeSize * k, n);
    }

    unsigned warpSum = 0;
    #pragma unroll
    for (unsigned k = 0; k < vectorsPerThread; ++k) {
        uint4& v = data[k];
        v.y += v.x;
        v.z += v.y;
        v.w += v.z;
        unsigned inclusive = warpScan(v.w);
        v = addOffset(v, warpSum + inclusive - v.w);
        warpSum += __shfl_sync(fullWarp, inclusive, 31);
    }

    if (lane == 0) warpOffsets[warp] = warpSum;
    __syncthreads();
    if (warp == 0) {
        unsigned sum = lane < warps ? warpOffsets[lane] : 0;
        unsigned inclusive = warpScan(sum);
        unsigned total = __shfl_sync(fullWarp, inclusive, warps - 1);
        unsigned offset = tileOffset(workspace + 1, tile, total);
        if (lane < warps) warpOffsets[lane] = offset + inclusive - sum;
    }
    __syncthreads();

    unsigned offset = warpOffsets[warp];
    #pragma unroll
    for (unsigned k = 0; k < vectorsPerThread; ++k) {
        store4(output, base + stripeSize * k, n, addOffset(data[k], offset));
    }
}

} // namespace scan
