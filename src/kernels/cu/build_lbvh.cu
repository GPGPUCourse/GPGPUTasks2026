#include "../shared_structs/bvh_node_gpu_shared.h"
#include "geometry_helpers.cu"
#include <cuda/atomic>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <thrust/system/cuda/execution_policy.h>

__global__ void compute_primitives(
    const float* vertices,
    const unsigned int* faces,
    AABBGPU* aabbs,
    float3* centroids,
    unsigned int nfaces)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= nfaces)
        return;

    uint3 f = loadFace(faces, i);

    float3 a = loadVertex(vertices, f.x);
    float3 b = loadVertex(vertices, f.y);
    float3 c = loadVertex(vertices, f.z);

    centroids[i] = { (a.x + b.x + c.x) / 3.0f, (a.y + b.y + c.y) / 3.0f, (a.z + b.z + c.z) / 3.0f };
    aabbs[i].min_x = fminf(a.x, fminf(b.x, c.x));
    aabbs[i].min_y = fminf(a.y, fminf(b.y, c.y));
    aabbs[i].min_z = fminf(a.z, fminf(b.z, c.z));

    aabbs[i].max_x = fmaxf(a.x, fmaxf(b.x, c.x));
    aabbs[i].max_y = fmaxf(a.y, fmaxf(b.y, c.y));
    aabbs[i].max_z = fmaxf(a.z, fmaxf(b.z, c.z));
}

__device__ AABBGPU merge(
    const AABBGPU& a,
    const AABBGPU& b)
{
    AABBGPU result;

    result.min_x = fminf(a.min_x, b.min_x);
    result.min_y = fminf(a.min_y, b.min_y);
    result.min_z = fminf(a.min_z, b.min_z);

    result.max_x = fmaxf(a.max_x, b.max_x);
    result.max_y = fmaxf(a.max_y, b.max_y);
    result.max_z = fmaxf(a.max_z, b.max_z);

    return result;
}

constexpr int REDUCTION_BLOCK_SIZE = 256;
__global__ void aabb_reduction(AABBGPU* aabbs_in,
    AABBGPU* aabbs_out,
    unsigned int n)
{
    __shared__ AABBGPU shared[REDUCTION_BLOCK_SIZE];

    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int tid = threadIdx.x;
    if (i < n) {
        shared[tid] = aabbs_in[i];
    } else {
        shared[tid].min_x = FLT_MAX;
        shared[tid].min_y = FLT_MAX;
        shared[tid].min_z = FLT_MAX;
        shared[tid].max_x = -FLT_MAX;
        shared[tid].max_y = -FLT_MAX;
        shared[tid].max_z = -FLT_MAX;
    }
    __syncthreads();
    for (unsigned int j = blockDim.x / 2; j > 0; j /= 2) {
        if (tid < j) {
            shared[tid] = merge(shared[tid], shared[tid + j]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        aabbs_out[blockIdx.x] = shared[0];
    }
}

__device__ float normalize_coord(float x, float lo, float hi)
{
    if (hi <= lo)
        return 0.0f;

    return fminf(1.0f, fmaxf(0.0f, (x - lo) / (hi - lo)));
}

__device__ unsigned int expandBits_aboba(unsigned int v)
{
    v = (v * 0x00010001u) & 0xFF0000FFu;
    v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u;
    v = (v * 0x00000005u) & 0x49249249u;

    return v;
}

__device__ unsigned int morton3D_aboba(float x, float y, float z)
{
    unsigned int ix = min((unsigned int)(x * 1024.0f), 1023u);
    unsigned int iy = min((unsigned int)(y * 1024.0f), 1023u);
    unsigned int iz = min((unsigned int)(z * 1024.0f), 1023u);

    return (expandBits_aboba(ix) << 2) | (expandBits_aboba(iy) << 1) | expandBits_aboba(iz);
}

__global__ void compute_morton_codes(const float3* centroids, const AABBGPU* sceneBounds,
    unsigned int* mortonCodes, unsigned int* leafTriIndices, unsigned int nfaces)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (nfaces <= i) {
        return;
    }
    float x = normalize_coord(centroids[i].x, sceneBounds->min_x, sceneBounds->max_x);
    float y = normalize_coord(centroids[i].y, sceneBounds->min_y, sceneBounds->max_y);
    float z = normalize_coord(centroids[i].z, sceneBounds->min_z, sceneBounds->max_z);

    mortonCodes[i] = morton3D_aboba(x, y, z);
    leafTriIndices[i] = i;
}

__global__ void initialize_leaves(const AABBGPU* aabbs, const unsigned int* leafTriIndices,
    BVHNodeGPU* nodes, unsigned int nfaces)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= nfaces)
        return;

    unsigned int leafIndex = nfaces - 1 + i;
    unsigned int faceId = leafTriIndices[i];

    nodes[leafIndex].aabb = aabbs[faceId];
    nodes[leafIndex].leftChildIndex = UINT32_MAX;
    nodes[leafIndex].rightChildIndex = UINT32_MAX;
}

__device__ int common_prefix(const unsigned int* codes, int n, int i, int j)
{
    if (j < 0 || j >= n)
        return -1;

    if (codes[i] == codes[j]) {
        return 32 + __clz(static_cast<unsigned int>(i ^ j));
    }

    return __clz(codes[i] ^ codes[j]);
}

__device__ void determine_range(const unsigned int* codes, int n, int i, int& first, int& last)
{
    int cpL = common_prefix(codes, n, i, i - 1);
    int cpR = common_prefix(codes, n, i, i + 1);

    int d = cpR > cpL ? 1 : -1;
    int deltaMin = common_prefix(codes, n, i, i - d);
    int lmax = 2;

    while (common_prefix(codes, n, i, i + lmax * d) > deltaMin) {
        lmax *= 2;
    }

    int l = 0;

    for (int t = lmax / 2; t > 0; t /= 2) {
        if (common_prefix(codes, n, i, i + (l + t) * d) > deltaMin) {
            l += t;
        }
    }

    int j = i + l * d;

    first = min(i, j);
    last = max(i, j);
}

__device__ int find_split(const unsigned int* codes, int n, int first, int last)
{
    int prefix = common_prefix(codes, n, first, last);

    int split = first;
    int step = last - first;

    do {
        step = (step + 1) / 2;

        int next = split + step;

        if (next < last) {
            if (common_prefix(codes, n, first, next) > prefix) {
                split = next;
            }
        }

    } while (step > 1);

    return split;
}

__global__ void build_topology(
    const unsigned int* mortonCodes,
    BVHNodeGPU* nodes,
    unsigned int* parents,
    int nfaces)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= nfaces - 1)
        return;

    int first, last;

    determine_range(mortonCodes, nfaces, i, first, last);

    int split = find_split(mortonCodes, nfaces, first, last);

    int leafStart = nfaces - 1;

    int left = (split == first) ? leafStart + split : split;

    int right = (split + 1 == last) ? leafStart + split + 1 : split + 1;

    nodes[i].leftChildIndex = left;
    nodes[i].rightChildIndex = right;

    parents[left] = i;
    parents[right] = i;

    if (i == 0) {
        parents[0] = UINT32_MAX;
    }
}

__global__ void propagate_aabb(
    BVHNodeGPU* nodes,
    const unsigned int* parents,
    unsigned int* counters,
    unsigned int nfaces)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= nfaces || nfaces <= 1)
        return;

    unsigned int current = nfaces - 1 + i;

    while (current != 0) {
        unsigned int parent = parents[current];

        cuda::atomic_ref<unsigned int, cuda::thread_scope_device> counter(counters[parent]);

        unsigned int old = counter.fetch_add(1u, cuda::memory_order_acq_rel);

        if (old == 0)
            return;

        unsigned int left = nodes[parent].leftChildIndex;
        unsigned int right = nodes[parent].rightChildIndex;

        nodes[parent].aabb = merge(nodes[left].aabb, nodes[right].aabb);

        current = parent;
    }
}

namespace cuda {

void build_lbvh(
    const gpu::gpu_mem_32f& vertices,
    const gpu::gpu_mem_32u& faces,
    gpu::shared_device_buffer_typed<BVHNodeGPU>& bvhNodes,
    gpu::gpu_mem_32u& leafTriIndices,
    unsigned int nfaces)
{
    if (nfaces == 0)
        return;

    gpu::Context context;
    cudaStream_t stream = context.cudaStream();

    gpu::shared_device_buffer_typed<AABBGPU> aabbs(nfaces);
    gpu::shared_device_buffer_typed<float3> centroids(nfaces);
    gpu::gpu_mem_32u mortonCodes(nfaces);

    gpu::gpu_mem_32u parents(2ull * nfaces - 1);

    gpu::gpu_mem_32u counters(nfaces - 1);

    gpu::WorkSize workSize(256, nfaces);

    compute_primitives<<<
        workSize.cuGridSize(),
        workSize.cuBlockSize(),
        0,
        stream>>>(
        vertices.cuptr(),
        faces.cuptr(),
        aabbs.cuptr(),
        centroids.cuptr(),
        nfaces);

    gpu::shared_device_buffer_typed<AABBGPU> aabbs_reduct(nfaces);
    AABBGPU* reduction_out = aabbs_reduct.cuptr();
    AABBGPU* reduction_in = aabbs.cuptr();
    unsigned int reduction_n = nfaces;

    while (reduction_n > 1) {
        unsigned int blocks = (reduction_n + REDUCTION_BLOCK_SIZE - 1) / REDUCTION_BLOCK_SIZE;
        aabb_reduction<<<
            blocks,
            REDUCTION_BLOCK_SIZE,
            0,
            stream>>>(reduction_in, reduction_out, reduction_n);
        reduction_in = reduction_out;
        reduction_n = (reduction_n + REDUCTION_BLOCK_SIZE - 1) / REDUCTION_BLOCK_SIZE;
        reduction_out += reduction_n;
    }

    AABBGPU* all = reduction_in;

    compute_morton_codes<<<
        workSize.cuGridSize(),
        workSize.cuBlockSize(),
        0,
        stream>>>(
        centroids.cuptr(),
        all,
        mortonCodes.cuptr(),
        leafTriIndices.cuptr(),
        nfaces);

    thrust::stable_sort_by_key(
        thrust::cuda::par.on(stream),
        thrust::device_pointer_cast(mortonCodes.cuptr()),
        thrust::device_pointer_cast(mortonCodes.cuptr() + nfaces),
        thrust::device_pointer_cast(leafTriIndices.cuptr()));

    build_topology<<<
        workSize.cuGridSize(),
        workSize.cuBlockSize(),
        0,
        stream>>>(
        mortonCodes.cuptr(),
        bvhNodes.cuptr(),
        parents.cuptr(),
        nfaces);

    initialize_leaves<<<
        workSize.cuGridSize(),
        workSize.cuBlockSize(),
        0,
        stream>>>(
        aabbs.cuptr(),
        leafTriIndices.cuptr(),
        bvhNodes.cuptr(),
        nfaces);

    cudaMemsetAsync(
        counters.cuptr(),
        0,
        (nfaces - 1) * sizeof(unsigned int),
        stream);

    propagate_aabb<<<
        workSize.cuGridSize(),
        workSize.cuBlockSize(),
        0,
        stream>>>(
        bvhNodes.cuptr(),
        parents.cuptr(),
        counters.cuptr(),
        nfaces);

    CUDA_CHECK_KERNEL(stream);
}

}