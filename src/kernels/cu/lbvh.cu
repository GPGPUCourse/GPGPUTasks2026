#include <libgpu/context.h>
#include <libgpu/shared_device_buffer.h>
#include <libgpu/cuda/utils.h>

#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cfloat>
#include <cstdint>
#include <algorithm>
#include <stdexcept>
#include <string>

#include "../shared_structs/aabb_gpu_shared.h"
#include "../shared_structs/bvh_node_gpu_shared.h"
#include "../shared_structs/morton_code_gpu_shared.h"

namespace {

constexpr unsigned int INVALID_NODE = 0xffffffffu;

__device__ __forceinline__ float3 load_vertex(const float* vertices, unsigned int i)
{
    return make_float3(vertices[3 * i + 0], vertices[3 * i + 1], vertices[3 * i + 2]);
}

__device__ __forceinline__ uint3 load_face(const unsigned int* faces, unsigned int i)
{
    return make_uint3(faces[3 * i + 0], faces[3 * i + 1], faces[3 * i + 2]);
}

// Ordered unsigned representation of a float.  It lets us use the fast
// integer atomics for centroid bounds, including negative coordinates.
__device__ __forceinline__ unsigned int float_ordered(float x)
{
    unsigned int u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ float ordered_float(unsigned int u)
{
    return __uint_as_float((u & 0x80000000u) ? (u ^ 0x80000000u) : ~u);
}

__device__ __forceinline__ unsigned int expand_bits(unsigned int v)
{
    v = (v * 0x00010001u) & 0xff0000ffu;
    v = (v * 0x00000101u) & 0x0f00f00fu;
    v = (v * 0x00000011u) & 0xc30c30c3u;
    v = (v * 0x00000005u) & 0x49249249u;
    return v;
}

__device__ __forceinline__ unsigned int morton3d(float x, float y, float z)
{
    x = fminf(fmaxf(x, 0.0f), 1.0f);
    y = fminf(fmaxf(y, 0.0f), 1.0f);
    z = fminf(fmaxf(z, 0.0f), 1.0f);
    unsigned int ix = min((unsigned int)(x * 1024.0f), 1023u);
    unsigned int iy = min((unsigned int)(y * 1024.0f), 1023u);
    unsigned int iz = min((unsigned int)(z * 1024.0f), 1023u);
    return (expand_bits(ix) << 2) | (expand_bits(iy) << 1) | expand_bits(iz);
}

__global__ void init_bounds_kernel(unsigned int* bounds)
{
    int i = threadIdx.x;
    if (i < 3) {
        bounds[i] = 0xffffffffu;       // largest ordered value (safe initial min)
        bounds[i + 3] = 0u;            // -infinity in ordered representation
    }
}

// Compute primitive boxes and the six centroid bounds in one pass.  The
// bounds are needed before Morton codes can be generated, so centroids are
// recomputed in the second kernel instead of storing an extra large array.
__global__ void primitive_boxes_kernel(
    const float* vertices, const unsigned int* faces,
    AABBGPU* boxes, unsigned int* bounds, unsigned int n)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    uint3 f = load_face(faces, i);
    float3 a = load_vertex(vertices, f.x);
    float3 b = load_vertex(vertices, f.y);
    float3 c = load_vertex(vertices, f.z);

    AABBGPU box;
    box.min_x = fminf(a.x, fminf(b.x, c.x));
    box.min_y = fminf(a.y, fminf(b.y, c.y));
    box.min_z = fminf(a.z, fminf(b.z, c.z));
    box.max_x = fmaxf(a.x, fmaxf(b.x, c.x));
    box.max_y = fmaxf(a.y, fmaxf(b.y, c.y));
    box.max_z = fmaxf(a.z, fmaxf(b.z, c.z));
    boxes[i] = box;

    float3 centroid = make_float3((a.x + b.x + c.x) / 3.0f,
                                  (a.y + b.y + c.y) / 3.0f,
                                  (a.z + b.z + c.z) / 3.0f);
    float cv[3] = {centroid.x, centroid.y, centroid.z};
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        unsigned int ordered = float_ordered(cv[k]);
        atomicMin(bounds + k, ordered);
        atomicMax(bounds + k + 3, ordered);
    }
}

__global__ void morton_codes_kernel(
    const float* vertices, const unsigned int* faces,
    const unsigned int* bounds, unsigned int* codes, unsigned int n)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float min_v[3], max_v[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        min_v[k] = ordered_float(bounds[k]);
        max_v[k] = ordered_float(bounds[k + 3]);
    }
    float dx = fmaxf(max_v[0] - min_v[0], 1e-9f);
    float dy = fmaxf(max_v[1] - min_v[1], 1e-9f);
    float dz = fmaxf(max_v[2] - min_v[2], 1e-9f);

    uint3 f = load_face(faces, i);
    float3 a = load_vertex(vertices, f.x);
    float3 b = load_vertex(vertices, f.y);
    float3 c = load_vertex(vertices, f.z);
    float3 centroid = make_float3((a.x + b.x + c.x) / 3.0f,
                                  (a.y + b.y + c.y) / 3.0f,
                                  (a.z + b.z + c.z) / 3.0f);
    codes[i] = morton3d((centroid.x - min_v[0]) / dx,
                        (centroid.y - min_v[1]) / dy,
                        (centroid.z - min_v[2]) / dz);
}

__global__ void init_indices_kernel(unsigned int* indices, unsigned int n)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) indices[i] = i;
}

__global__ void init_leaves_kernel(
    const AABBGPU* boxes, const unsigned int* leaf_faces,
    BVHNodeGPU* nodes, unsigned int* ready, unsigned int n)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    BVHNodeGPU& leaf = nodes[n - 1 + i];
    leaf.aabb = boxes[leaf_faces[i]];
    ready[i + n - 1] = 1u;
    leaf.leftChildIndex = INVALID_NODE;
    leaf.rightChildIndex = INVALID_NODE;
}

__device__ __forceinline__ int common_prefix(
    const unsigned int* codes, unsigned int n, int i, int j)
{
    if (j < 0 || j >= (int)n) return -1;
    unsigned int ci = codes[i];
    unsigned int cj = codes[j];
    if (ci == cj) {
        unsigned int different = (unsigned int)i ^ (unsigned int)j;
        return different == 0 ? 64 : 32 + __clz(different);
    }
    return __clz(ci ^ cj);
}

__device__ __forceinline__ void determine_range(
    const unsigned int* codes, unsigned int n, int i, int& first, int& last)
{
    int cp_left = common_prefix(codes, n, i, i - 1);
    int cp_right = common_prefix(codes, n, i, i + 1);
    int direction = (cp_right > cp_left) ? 1 : -1;
    int delta_min = common_prefix(codes, n, i, i - direction);
    int max_length = 2;
    while (common_prefix(codes, n, i, i + max_length * direction) > delta_min)
        max_length <<= 1;

    int length = 0;
    for (int step = max_length >> 1; step > 0; step >>= 1) {
        if (common_prefix(codes, n, i, i + (length + step) * direction) > delta_min)
            length += step;
    }
    int j = i + length * direction;
    first = min(i, j);
    last = max(i, j);
}

__device__ __forceinline__ int find_split(
    const unsigned int* codes, unsigned int n, int first, int last)
{
    if (first == last) return first;
    int common = common_prefix(codes, n, first, last);
    int split = first;
    int step = last - first;
    do {
        step = (step + 1) >> 1;
        int candidate = split + step;
        if (candidate < last &&
            common_prefix(codes, n, first, candidate) > common)
            split = candidate;
    } while (step > 1);
    return split;
}

// Karras' parallel LBVH topology construction.  Internal nodes are 0..n-2;
// leaves are n-1..2n-2 and refer to the sorted primitive indices.
__global__ void internal_nodes_kernel(
    const unsigned int* codes, BVHNodeGPU* nodes,
    unsigned int* parents, unsigned int* pending, unsigned int n)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n - 1) return;

    int first, last;
    determine_range(codes, n, i, first, last);
    int split = find_split(codes, n, first, last);

    int left = (split == first) ? (int)(n - 1 + split) : split;
    int right = (split + 1 == last) ? (int)(n - 1 + split + 1) : split + 1;
    nodes[i].leftChildIndex = (unsigned int)left;
    nodes[i].rightChildIndex = (unsigned int)right;

    if ((unsigned int)left < n - 1) {
        parents[left] = i;
        atomicAdd(pending + i, 1u);
    }
    if ((unsigned int)right < n - 1) {
        parents[right] = i;
        atomicAdd(pending + i, 1u);
    }
}

// A node becomes ready when all of its internal children have produced an
// AABB. Leaves are marked ready by init_leaves_kernel. Each pass scans the
// internal nodes; a node whose pending count reaches zero is merged and its
// parent becomes eligible on the next pass (or later in this same pass).
__global__ void propagate_pass_kernel(
    BVHNodeGPU* nodes, const unsigned int* parents,
    unsigned int* pending, unsigned int* ready,
    unsigned int* completed, unsigned int n)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n - 1 || ready[i] || pending[i] != 0) return;

    const AABBGPU& left = nodes[nodes[i].leftChildIndex].aabb;
    const AABBGPU& right = nodes[nodes[i].rightChildIndex].aabb;
    AABBGPU box;
    box.min_x = fminf(left.min_x, right.min_x);
    box.min_y = fminf(left.min_y, right.min_y);
    box.min_z = fminf(left.min_z, right.min_z);
    box.max_x = fmaxf(left.max_x, right.max_x);
    box.max_y = fmaxf(left.max_y, right.max_y);
    box.max_z = fmaxf(left.max_z, right.max_z);
    nodes[i].aabb = box;
    ready[i] = 1u;
    __threadfence();

    unsigned int parent = parents[i];
    if (parent != INVALID_NODE) atomicSub(pending + parent, 1u);
    atomicAdd(completed, 1u);
}

inline void check_cuda(cudaError_t error, const char* what)
{
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(error));
    }
}

template <typename T>
inline T* allocate(size_t count)
{
    T* ptr = nullptr;
    check_cuda(cudaMalloc((void**)&ptr, (count ? count : 1) * sizeof(T)), "cudaMalloc");
    return ptr;
}

} // namespace

namespace cuda {

void build_lbvh(const gpu::gpu_mem_32f& vertices,
                const gpu::gpu_mem_32u& faces,
                gpu::shared_device_buffer_typed<BVHNodeGPU>& nodes,
                gpu::gpu_mem_32u& leaf_faces,
                unsigned int n)
{
    gpu::Context context;
    rassert(context.type() == gpu::Context::TypeCUDA, 7654321);
    cudaStream_t stream = context.cudaStream();
    if (n == 0) return;

    nodes.resizeN(2 * n - 1);
    leaf_faces.resizeN(n);

    unsigned int total = 2 * n - 1;
    AABBGPU* boxes = allocate<AABBGPU>(n);
    unsigned int* codes = allocate<unsigned int>(n);
    unsigned int* sorted_codes = allocate<unsigned int>(n);
    unsigned int* sorted_indices = allocate<unsigned int>(n);
    unsigned int* parents = allocate<unsigned int>(total);
    unsigned int* pending = allocate<unsigned int>(total);
    unsigned int* ready = allocate<unsigned int>(total);
    unsigned int* counters = allocate<unsigned int>(1); // completed internal nodes
    unsigned int* bounds = allocate<unsigned int>(6);

    check_cuda(cudaMemsetAsync(parents, 0xff, total * sizeof(unsigned int), stream), "memset parents");
    check_cuda(cudaMemsetAsync(pending, 0, total * sizeof(unsigned int), stream), "memset pending");
    check_cuda(cudaMemsetAsync(ready, 0, total * sizeof(unsigned int), stream), "memset ready");
    check_cuda(cudaMemsetAsync(counters, 0, sizeof(unsigned int), stream), "memset counters");
    init_bounds_kernel<<<1, 32, 0, stream>>>(bounds);
    check_cuda(cudaGetLastError(), "init bounds");

    unsigned int threads = 256;
    unsigned int blocks = (n + threads - 1) / threads;
    primitive_boxes_kernel<<<blocks, threads, 0, stream>>>(
        vertices.cuptr(), faces.cuptr(), boxes, bounds, n);
    check_cuda(cudaGetLastError(), "primitive boxes");
    morton_codes_kernel<<<blocks, threads, 0, stream>>>(
        vertices.cuptr(), faces.cuptr(), bounds, codes, n);
    check_cuda(cudaGetLastError(), "morton codes");

    // Initialize the values to be sorted. CUB sorts keys and values together.
    init_indices_kernel<<<blocks, threads, 0, stream>>>(leaf_faces.cuptr(), n);
    check_cuda(cudaGetLastError(), "init indices");

    // CUB temporary storage is queried and allocated once per build.  The
    // out-of-place interface keeps the input and output ranges distinct.
    size_t temp_bytes = 0;
    check_cuda(cub::DeviceRadixSort::SortPairs(nullptr, temp_bytes,
        codes, sorted_codes, leaf_faces.cuptr(), sorted_indices,
        n, 0, 32, stream), "radix sort size query");
    unsigned char* temp = allocate<unsigned char>(temp_bytes);
    check_cuda(cub::DeviceRadixSort::SortPairs(temp, temp_bytes,
        codes, sorted_codes, leaf_faces.cuptr(), sorted_indices,
        n, 0, 32, stream), "radix sort");
    check_cuda(cudaMemcpyAsync(leaf_faces.cuptr(), sorted_indices,
        n * sizeof(unsigned int), cudaMemcpyDeviceToDevice, stream), "copy sorted indices");

    init_leaves_kernel<<<blocks, threads, 0, stream>>>(
        boxes, sorted_indices, nodes.cuptr(), ready, n);
    check_cuda(cudaGetLastError(), "init leaves");

    if (n > 1) {
        internal_nodes_kernel<<<blocks, threads, 0, stream>>>(
            sorted_codes, nodes.cuptr(), parents, pending, n);
        check_cuda(cudaGetLastError(), "internal nodes");
    }

    unsigned int done = 0;
    for (int pass = 0; pass < 128 && done < n - 1; ++pass) {
        unsigned int previous = done;
        propagate_pass_kernel<<<blocks, threads, 0, stream>>>(
            nodes.cuptr(), parents, pending, ready, counters, n);
        check_cuda(cudaGetLastError(), "propagate boxes");
        check_cuda(cudaStreamSynchronize(stream), "LBVH propagation synchronization");
        check_cuda(cudaMemcpy(&done, counters, sizeof(unsigned int), cudaMemcpyDeviceToHost),
            "read propagation progress");
        if (done == previous && done < n - 1)
            throw ::std::runtime_error("LBVH propagation made no progress");
    }
    if (done != n - 1) throw ::std::runtime_error("LBVH propagation did not finish");
    check_cuda(cudaStreamSynchronize(stream), "LBVH build synchronization");
    check_cuda(cudaFree(temp), "free radix temp");
    check_cuda(cudaFree(boxes), "free boxes");
    check_cuda(cudaFree(codes), "free codes");
    check_cuda(cudaFree(sorted_codes), "free sorted codes");
    check_cuda(cudaFree(sorted_indices), "free sorted indices");
    check_cuda(cudaFree(parents), "free parents");
    check_cuda(cudaFree(pending), "free pending");
    check_cuda(cudaFree(ready), "free ready");
    check_cuda(cudaFree(counters), "free counters");
    check_cuda(cudaFree(bounds), "free bounds");
}

} // namespace cuda
