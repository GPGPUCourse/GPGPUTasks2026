#ifdef __CLION_IDE__
#include <libgpu/opencl/cl/clion_defines.cl> // This file helps CLion IDE to know what additional functions exists in OpenCL's extended C99
#endif

#include "../shared_structs/bvh_node_gpu_shared.h"
#include "../shared_structs/aabb_gpu_shared.h"
#include "helpers/rassert.cl"
#include "../defines.h"

#include "geometry_helpers.cl"

static inline uint get_morton(uint3 p)
{
    uint res = 0;
    for (uint bit = 0; bit < 10; ++bit) {
        res |= ((p.x >> bit) & 1u) << (3 * bit + 2);
        res |= ((p.y >> bit) & 1u) << (3 * bit + 1);
        res |= ((p.z >> bit) & 1u) << (3 * bit);
    }
    return res;
}

__attribute__((reqd_work_group_size(GROUP_SIZE, 1, 1)))
__kernel void compute_morton_code(
    __global const float* vertices,
    __global const uint* faces,
    __global uint* morton,
    __global uint* id,
    __global const float* sceneBounds,
    int n
) {
    int i = get_global_id(0);
    if (i >= n) return;
    id[i] = i;
    uint3 f = loadFace(faces, i);
    float3 a = loadVertex(vertices, f.x);
    float3 b = loadVertex(vertices, f.y);
    float3 c = loadVertex(vertices, f.z);
    float3 centroid = (a + b + c) / 3.0f;
    float3 sceneMin = vload3(0, sceneBounds);
    float3 sceneMax = vload3(1, sceneBounds);
    float3 diff = sceneMax - sceneMin;
    float3 normalized = (centroid - sceneMin) / diff;
    uint3 q = convert_uint3(clamp(normalized * 1024.0f, 0.0f, 1023.0f));
    morton[i] = get_morton(q);
}

static inline int delta(
    int i,
    int j,
    __global const uint* morton,
    int n
) {
    if (j < 0 || j >= n) return -1;
    return (morton[i] == morton[j] ? 32 + clz(i ^ j) : clz(morton[i] ^ morton[j]));
}

static inline int find_split(
    int first,
    int last,
    __global const uint* morton,
    int n
) {
    int val = delta(first, last, morton, n);
    int l = first, r = last;
    while (r - l > 1) {
        int mid = l + (r - l) / 2;
        if (delta(first, mid, morton, n) > val) {
            l = mid;
        }
        else {
            r = mid;
        }
    }
    return l;
}

__attribute__((reqd_work_group_size(GROUP_SIZE, 1, 1)))
__kernel void build_node(
    __global const uint* morton,
    __global BVHNodeGPU* nodes,
    __global int* parents,
    int n
) {
    int i = get_global_id(0);
    if (i >= n - 1) return;
    int leafStart = n - 1;
    int deltaLeft = delta(i, i - 1, morton, n);
    int deltaRight = delta(i, i + 1, morton, n);
    int d = deltaRight > deltaLeft ? 1 : -1;
    int deltaMin = delta(i, i - d, morton, n);
    int lmax = 2;
    while (delta(i, i + lmax * d, morton, n) > deltaMin) {
        lmax <<= 1;
    }
    int l = 0;
    for (int step = lmax >> 1; step > 0; step >>= 1) {
        if (delta(i, i + (l + step) * d, morton, n) > deltaMin) {
            l += step;
        }
    }
    int j = i + l * d;
    int first = min(i, j);
    int last = max(i, j);
    int split = find_split(first, last, morton, n);
    int left = (first == split) ? leafStart + split : split;
    int right = (split + 1 == last) ? leafStart + split + 1 : split + 1;
    nodes[i].leftChildIndex = left;
    nodes[i].rightChildIndex = right;
    parents[left] = i;
    parents[right] = i;
    if (i == 0) parents[0] = -1;
}

__attribute__((reqd_work_group_size(GROUP_SIZE, 1, 1)))
__kernel void build_aabb(
    __global const float* vertices,
    __global const uint* faces,
    __global const uint* id,
    __global BVHNodeGPU* nodes,
    __global const int* parents,
    volatile __global uint* counters,
    int n
) {
    int i = get_global_id(0);
    if (i >= n) return;

    int leafStart = n - 1;
    int current = leafStart + i;
    uint3 f = loadFace(faces, id[i]);
    float3 a = loadVertex(vertices, f.x);
    float3 b = loadVertex(vertices, f.y);
    float3 c = loadVertex(vertices, f.z);
    float3 boxMin = fmin(a, fmin(b, c));
    float3 boxMax = fmax(a, fmax(b, c));

    nodes[current].aabb.min_x = boxMin.x;
    nodes[current].aabb.min_y = boxMin.y;
    nodes[current].aabb.min_z = boxMin.z;
    nodes[current].aabb.max_x = boxMax.x;
    nodes[current].aabb.max_y = boxMax.y;
    nodes[current].aabb.max_z = boxMax.z;

    while (current != 0) {
        int parent = parents[current];
        write_mem_fence(CLK_GLOBAL_MEM_FENCE);
        uint old = atomic_inc(&counters[parent]);
        if (old == 0) return;
        read_mem_fence(CLK_GLOBAL_MEM_FENCE);
        int left = nodes[parent].leftChildIndex;
        int right = nodes[parent].rightChildIndex;

        nodes[parent].aabb.min_x = fmin(nodes[left].aabb.min_x, nodes[right].aabb.min_x);
        nodes[parent].aabb.min_y = fmin(nodes[left].aabb.min_y, nodes[right].aabb.min_y);
        nodes[parent].aabb.min_z = fmin(nodes[left].aabb.min_z, nodes[right].aabb.min_z);
        nodes[parent].aabb.max_x = fmax(nodes[left].aabb.max_x, nodes[right].aabb.max_x);
        nodes[parent].aabb.max_y = fmax(nodes[left].aabb.max_y, nodes[right].aabb.max_y);
        nodes[parent].aabb.max_z = fmax(nodes[left].aabb.max_z, nodes[right].aabb.max_z);

        current = parent;
    }
}
