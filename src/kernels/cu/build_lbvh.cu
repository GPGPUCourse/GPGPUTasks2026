#include <libgpu/context.h>
#include <libgpu/work_size.h>
#include <libgpu/shared_device_buffer.h>

#include <libgpu/cuda/cu/common.cu>

#include <cub/cub.cuh>

#include "../shared_structs/bvh_node_gpu_shared.h"
#include "../shared_structs/morton_code_gpu_shared.h"
#include "../defines.h"
#include "helpers/rassert.cu"

#include "geometry_helpers.cu"

static __device__ uint float_to_ordered(float f)
{
    uint u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

static __device__ float ordered_to_float(uint u)
{
    return __uint_as_float((u & 0x80000000u) ? (u & 0x7FFFFFFFu) : ~u);
}

static __device__ float3 centroid(const float* vertices, const unsigned int* faces, uint i)
{
    uint3 f = loadFace(faces, i);
    float3 a = loadVertex(vertices, f.x);
    float3 b = loadVertex(vertices, f.y);
    float3 c = loadVertex(vertices, f.z);
    return make_float3((a.x + b.x + c.x) * (1.0f / 3.0f), (a.y + b.y + c.y) * (1.0f / 3.0f), (a.z + b.z + c.z) * (1.0f / 3.0f));
}

__global__ void lbvh_centroids_bbox(
    const float* vertices,
    const unsigned int* faces,
    uint* bbox,
    uint n)
{
    float mn[3] = {FLT_MAX, FLT_MAX, FLT_MAX};
    float mx[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
    for (uint i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float3 c = centroid(vertices, faces, i);
        mn[0] = fminf(mn[0], c.x); mn[1] = fminf(mn[1], c.y); mn[2] = fminf(mn[2], c.z);
        mx[0] = fmaxf(mx[0], c.x); mx[1] = fmaxf(mx[1], c.y); mx[2] = fmaxf(mx[2], c.z);
    }
    for (int k = 0; k < 3; ++k) {
        for (int off = 16; off > 0; off >>= 1) {
            mn[k] = fminf(mn[k], __shfl_down_sync(0xFFFFFFFFu, mn[k], off));
            mx[k] = fmaxf(mx[k], __shfl_down_sync(0xFFFFFFFFu, mx[k], off));
        }
    }
    if ((threadIdx.x & 31) == 0) {
        for (int k = 0; k < 3; ++k) {
            atomicMin(&bbox[k], float_to_ordered(mn[k]));
            atomicMax(&bbox[3 + k], float_to_ordered(mx[k]));
        }
    }
}

static __device__ uint expand_bits(uint v)
{
    v = (v * 0x00010001u) & 0xFF0000FFu;
    v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u;
    v = (v * 0x00000005u) & 0x49249249u;
    return v;
}

static __device__ MortonCode morton_code(float x, float y, float z)
{
    uint ix = min(max((int) (x * 1024.0f), 0), 1023);
    uint iy = min(max((int) (y * 1024.0f), 0), 1023);
    uint iz = min(max((int) (z * 1024.0f), 0), 1023);
    return (expand_bits(ix) << 2) | (expand_bits(iy) << 1) | expand_bits(iz);
}

__global__ void lbvh_morton_codes(
    const float* vertices,
    const unsigned int* faces,
    const uint* bbox,
    MortonCode* codes,
    uint* ids,
    uint n)
{
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float mnx = ordered_to_float(bbox[0]), mny = ordered_to_float(bbox[1]), mnz = ordered_to_float(bbox[2]);
    float dx = fmaxf(ordered_to_float(bbox[3]) - mnx, 1e-9f);
    float dy = fmaxf(ordered_to_float(bbox[4]) - mny, 1e-9f);
    float dz = fmaxf(ordered_to_float(bbox[5]) - mnz, 1e-9f);
    float3 c = centroid(vertices, faces, i);
    float nx = fminf(fmaxf((c.x - mnx) / dx, 0.0f), 1.0f);
    float ny = fminf(fmaxf((c.y - mny) / dy, 0.0f), 1.0f);
    float nz = fminf(fmaxf((c.z - mnz) / dz, 0.0f), 1.0f);
    codes[i] = morton_code(nx, ny, nz);
    ids[i] = i;
}

static __device__ int common_prefix(const MortonCode* codes, int n, int i, int j)
{
    if (j < 0 || j >= n) return -1;
    MortonCode ci = codes[i];
    MortonCode cj = codes[j];
    if (ci == cj) return 32 + __clz((uint) i ^ (uint) j);
    return __clz(ci ^ cj);
}

__global__ void lbvh_internal_nodes(
    const MortonCode* codes,
    BVHNodeGPU* nodes,
    uint* parents,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n - 1) return;

    int d = (common_prefix(codes, n, i, i + 1) > common_prefix(codes, n, i, i - 1)) ? 1 : -1;
    int delta_min = common_prefix(codes, n, i, i - d);
    int lmax = 2;
    while (common_prefix(codes, n, i, i + lmax * d) > delta_min) lmax <<= 1;
    int l = 0;
    for (int t = lmax >> 1; t > 0; t >>= 1) {
        if (common_prefix(codes, n, i, i + (l + t) * d) > delta_min) l += t;
    }
    int j = i + l * d;
    int first = min(i, j);
    int last = max(i, j);

    int prefix = common_prefix(codes, n, first, last);
    int split = first;
    int step = last - first;
    do {
        step = (step + 1) >> 1;
        int new_split = split + step;
        if (new_split < last && common_prefix(codes, n, first, new_split) > prefix) split = new_split;
    } while (step > 1);

    uint left = (split == first) ? (n - 1 + split) : split;
    uint right = (split + 1 == last) ? (n - 1 + split + 1) : (split + 1);
    nodes[i].leftChildIndex = left;
    nodes[i].rightChildIndex = right;
    parents[left] = i;
    parents[right] = i;
}

static __device__ AABBGPU load_aabb_cg(const BVHNodeGPU* node)
{
    AABBGPU a;
    a.min_x = __ldcg(&node->aabb.min_x);
    a.min_y = __ldcg(&node->aabb.min_y);
    a.min_z = __ldcg(&node->aabb.min_z);
    a.max_x = __ldcg(&node->aabb.max_x);
    a.max_y = __ldcg(&node->aabb.max_y);
    a.max_z = __ldcg(&node->aabb.max_z);
    return a;
}

__global__ void lbvh_leaves_and_aabbs(
    const float* vertices,
    const unsigned int* faces,
    const uint* leaf_tri_indices,
    const uint* parents,
    BVHNodeGPU* nodes,
    uint* flags,
    uint n)
{
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    uint3 f = loadFace(faces, leaf_tri_indices[i]);
    float3 a = loadVertex(vertices, f.x);
    float3 b = loadVertex(vertices, f.y);
    float3 c = loadVertex(vertices, f.z);
    uint cur = n - 1 + i;
    nodes[cur].aabb.min_x = fminf(fminf(a.x, b.x), c.x);
    nodes[cur].aabb.min_y = fminf(fminf(a.y, b.y), c.y);
    nodes[cur].aabb.min_z = fminf(fminf(a.z, b.z), c.z);
    nodes[cur].aabb.max_x = fmaxf(fmaxf(a.x, b.x), c.x);
    nodes[cur].aabb.max_y = fmaxf(fmaxf(a.y, b.y), c.y);
    nodes[cur].aabb.max_z = fmaxf(fmaxf(a.z, b.z), c.z);
    nodes[cur].leftChildIndex = 0xFFFFFFFFu;
    nodes[cur].rightChildIndex = 0xFFFFFFFFu;

    while (cur != 0) {
        uint p = parents[cur];
        __threadfence();
        if (atomicAdd(&flags[p], 1) == 0) return;
        __threadfence();
        AABBGPU l = load_aabb_cg(&nodes[nodes[p].leftChildIndex]);
        AABBGPU r = load_aabb_cg(&nodes[nodes[p].rightChildIndex]);
        nodes[p].aabb.min_x = fminf(l.min_x, r.min_x);
        nodes[p].aabb.min_y = fminf(l.min_y, r.min_y);
        nodes[p].aabb.min_z = fminf(l.min_z, r.min_z);
        nodes[p].aabb.max_x = fmaxf(l.max_x, r.max_x);
        nodes[p].aabb.max_y = fmaxf(l.max_y, r.max_y);
        nodes[p].aabb.max_z = fmaxf(l.max_z, r.max_z);
        cur = p;
    }
}

namespace cuda {
void build_lbvh(
    const gpu::gpu_mem_32f &vertices, const gpu::gpu_mem_32u &faces, unsigned int nfaces,
    gpu::shared_device_buffer_typed<BVHNodeGPU> &nodes, gpu::gpu_mem_32u &leafTriIndices,
    gpu::gpu_mem_32u &codes, gpu::gpu_mem_32u &codes_sorted, gpu::gpu_mem_32u &ids,
    gpu::gpu_mem_32u &parents, gpu::gpu_mem_32u &flags, gpu::gpu_mem_32u &bbox,
    gpu::gpu_mem_32u &sort_tmp)
{
    gpu::Context context;
    rassert(context.type() == gpu::Context::TypeCUDA, 34523543124312, context.type());
    cudaStream_t stream = context.cudaStream();
    uint n = nfaces;
    uint blocks = (n + GROUP_SIZE - 1) / GROUP_SIZE;

    CUDA_SAFE_CALL(cudaMemsetAsync(bbox.cuptr(), 0xFF, 3 * sizeof(uint), stream));
    CUDA_SAFE_CALL(cudaMemsetAsync(bbox.cuptr() + 3, 0x00, 3 * sizeof(uint), stream));
    CUDA_SAFE_CALL(cudaMemsetAsync(flags.cuptr(), 0x00, flags.size(), stream));

    ::lbvh_centroids_bbox<<<std::min(blocks, 1024u), GROUP_SIZE, 0, stream>>>(vertices.cuptr(), faces.cuptr(), bbox.cuptr(), n);
    CUDA_CHECK_KERNEL(stream);

    ::lbvh_morton_codes<<<blocks, GROUP_SIZE, 0, stream>>>(vertices.cuptr(), faces.cuptr(), bbox.cuptr(), codes.cuptr(), ids.cuptr(), n);
    CUDA_CHECK_KERNEL(stream);

    size_t tmp_bytes = 0;
    CUDA_SAFE_CALL(cub::DeviceRadixSort::SortPairs(nullptr, tmp_bytes, codes.cuptr(), codes_sorted.cuptr(), ids.cuptr(), leafTriIndices.cuptr(), n, 0, 30, stream));
    if (sort_tmp.size() < tmp_bytes) sort_tmp.resizeN((tmp_bytes + 3) / 4);
    CUDA_SAFE_CALL(cub::DeviceRadixSort::SortPairs(sort_tmp.cuptr(), tmp_bytes, codes.cuptr(), codes_sorted.cuptr(), ids.cuptr(), leafTriIndices.cuptr(), n, 0, 30, stream));

    if (n > 1) {
        ::lbvh_internal_nodes<<<(n - 1 + GROUP_SIZE - 1) / GROUP_SIZE, GROUP_SIZE, 0, stream>>>(codes_sorted.cuptr(), nodes.cuptr(), parents.cuptr(), n);
        CUDA_CHECK_KERNEL(stream);
    }

    ::lbvh_leaves_and_aabbs<<<blocks, GROUP_SIZE, 0, stream>>>(vertices.cuptr(), faces.cuptr(), leafTriIndices.cuptr(), parents.cuptr(), nodes.cuptr(), flags.cuptr(), n);
    CUDA_CHECK_KERNEL(stream);
}
} // namespace cuda
