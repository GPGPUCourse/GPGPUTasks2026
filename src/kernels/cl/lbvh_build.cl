#ifdef __CLION_IDE__
#include <libgpu/opencl/cl/clion_defines.cl>
#endif

#include "helpers/rassert.cl"
#include "../defines.h"

#include "../shared_structs/camera_gpu_shared.h"
#include "../shared_structs/bvh_node_gpu_shared.h"
#include "../shared_structs/aabb_gpu_shared.h"

#include "camera_helpers.cl"
#include "geometry_helpers.cl"
#include "random_helpers.cl"

static inline int delta(
    __global const uint* mc,
    int n,
    int i,
    int j
) {
    if (j < 0 || j >= n) return -1;

    uint diff = mc[i] ^ mc[j];
    return diff == 0u ? 32 + (int)clz((uint)i ^ (uint)j) : (int)clz(diff);
}

__kernel void build_lbvh(
    uint                 n,            // число кодов Мортона
    __global const uint* mc,           // morton codes, длина n
    __global BVHNodeGPU* bvh_nodes,    // BVH-дерево, записывать сюда детей вершин, длина 2n-1
    __global uint*       parents       // индексы родителей вершин (другие вершины), длина 2n-1
) {
    const int i = get_global_id(0);

    if (i == 0 && n >= 1) {
        parents[0] = 0xFFFFFFFFu;
    }

    if (i + 1 >= n) {
        return;
    }

    int d = delta(mc, n, i + 1, i) - delta(mc, n, i, i - 1) > 0 ? 1 : -1;
    int delta_min = delta(mc, n, i, i - d);

    int l_max = 2;
    while (delta(mc, n, i, i + l_max * d) > delta_min) {
        l_max *= 2;
    }

    int ll = 0;
    // бинподъём, пока разница не превышает delta_min, таким образом находим второй конец отрезка
    for (int t = l_max / 2; t > 0; t /= 2) {
        if (delta(mc, n, i, i + (ll + t) * d) > delta_min) {
            ll += t;
        }
    }

    int j = i + ll * d;

    int delta_node = delta(mc, n, i, j);
    int s = 0;

    // ищем позицию сплита бинпоиском
    int pw = 1;
    while (true) {
        pw *= 2;
        int t = (ll + pw - 1) / pw;
        if (delta(mc, n, i, i + (s + t) * d) > delta_node) {
            s += t;
        }

        if (t == 1) {
            break;
        }
    }

    int split_pos = i + s * d + min(d, 0);

    // текущая вершина отвечает за отрезок [l; r]
    // левый ребенок за [l; split_pos]
    // правый ребенок за [split_pos+1; r]
    int l = min(i, j);
    int r = max(i, j);

    // индексы детей получаем, как конец подотрезка левого
    // и начало подотрезка правого, за исключением листьев
    uint leafsStart = n - 1;
    uint left = (split_pos == l)
        ? leafsStart + (uint)split_pos
        : (uint)split_pos;
    uint right = (split_pos + 1 == r)
        ? leafsStart + (uint)(split_pos + 1)
        : (uint)(split_pos + 1);

    bvh_nodes[i].leftChildIndex = left;
    bvh_nodes[i].rightChildIndex = right;
    parents[left] = (uint)i;
    parents[right] = (uint)i;
}

__kernel void calc_aabb(
    uint                 n,              // число кодов Мортона
    __global const uint* parents,        // индексы родителей вершин (другие вершины), длина 2n-1
    __global BVHNodeGPU* bvh_nodes,      // BVH-дерево, записывать сюда AABB, длина 2n-1
    __global uint*       children_counts // счётчики готовности детей для внутренних узлов дерева, длина n-1
) {
    const int i = get_global_id(0);

    if (i >= n) {
        return;
    }

    uint current_node = i + n - 1;

    while (current_node != 0) {
        uint parent = parents[current_node];
        uint old_count = atomic_inc(&children_counts[parent]);
        if (old_count == 0) {
            break;
        }

        uint left  = bvh_nodes[parent].leftChildIndex;
        uint right = bvh_nodes[parent].rightChildIndex;

        AABBGPU left_box = bvh_nodes[left].aabb;
        AABBGPU right_box = bvh_nodes[right].aabb;
        AABBGPU merged;
        merged.min_x = fmin(left_box.min_x, right_box.min_x);
        merged.min_y = fmin(left_box.min_y, right_box.min_y);
        merged.min_z = fmin(left_box.min_z, right_box.min_z);
        merged.max_x = fmax(left_box.max_x, right_box.max_x);
        merged.max_y = fmax(left_box.max_y, right_box.max_y);
        merged.max_z = fmax(left_box.max_z, right_box.max_z);
        bvh_nodes[parent].aabb = merged;

        current_node = parent;
    }
}
