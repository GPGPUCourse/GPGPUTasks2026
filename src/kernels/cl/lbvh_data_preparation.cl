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

#define EPS 1e-8f

// В result_centroids пишет центроид i-го треугольника
__kernel void determine_centroids(
    uint                  nfaces,          // кол-во треугольников
    __global const float* vertices,        // массив координат всех вершин треугольников
    __global const uint*  faces,           // треугольники, len=3*nfaces. Ссылается на vertices
    __global       float* result_centroids // результат: массив центроидов размера 3*n (каждый центроид занимает 3 элемента)
) {
    uint faceId = get_global_id(0);

    if (faceId >= nfaces) {
        return;
    }

    uint3 face = loadFace(faces, faceId);
    float3 a = loadVertex(vertices, face.x);
    float3 b = loadVertex(vertices, face.y);
    float3 c = loadVertex(vertices, face.z);

    a = (a + b + c) / 3;

    vstore3(a, faceId, result_centroids);
}

// При помощи редукции вычисляет поккординатный минимум в work group-е
__kernel void find_min_coords(
    uint                  n,                // длина входного массива
    __global const float* min_points,       // массив минимумов точек размера 3*n (каждая точка занимает 3 элемента)
    __global float*       result_min_points // результат: массив минимумов точек размера 3*ceil(n/GROUP_SIZE), где каждая точка это минимум по GROUP_SIZE подряд идущим точкам
) {
    const uint i = get_global_id(0);
    const uint local_index = get_local_id(0);

    __local float x_values[GROUP_SIZE];
    __local float y_values[GROUP_SIZE];
    __local float z_values[GROUP_SIZE];
    if (i < n) {
        x_values[local_index] = min_points[3 * i];
        y_values[local_index] = min_points[3 * i + 1];
        z_values[local_index] = min_points[3 * i + 2];
    } else {
        x_values[local_index] = FLT_MAX;
        y_values[local_index] = FLT_MAX;
        z_values[local_index] = FLT_MAX;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint pow = GROUP_SIZE / 2; pow > 0; pow >>= 1) {
        uint right = local_index + pow;

        if (local_index < pow) {
            x_values[local_index] = min(x_values[local_index], x_values[right]);
            y_values[local_index] = min(y_values[local_index], y_values[right]);
            z_values[local_index] = min(z_values[local_index], z_values[right]);
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (local_index == 0) {
        result_min_points[i / GROUP_SIZE * 3] = x_values[0];
        result_min_points[i / GROUP_SIZE * 3 + 1] = y_values[0];
        result_min_points[i / GROUP_SIZE * 3 + 2] = z_values[0];
    }
}

// При помощи редукции вычисляет поккординатный максимум в work group-е
__kernel void find_max_coords(
    uint                  n,                // длина входного массива
    __global const float* max_points,       // массив максимумов точек размера 3*n (каждая точка занимает 3 элемента)
    __global float*       result_max_points // результат: массив максимумов точек размера 3*ceil(n/GROUP_SIZE), где каждая точка это максимум по GROUP_SIZE подряд идущим точкам
) {
    const uint i = get_global_id(0);
    const uint local_index = get_local_id(0);

    __local float x_values[GROUP_SIZE];
    __local float y_values[GROUP_SIZE];
    __local float z_values[GROUP_SIZE];
    if (i < n) {
        x_values[local_index] = max_points[3 * i];
        y_values[local_index] = max_points[3 * i + 1];
        z_values[local_index] = max_points[3 * i + 2];
    } else {
        x_values[local_index] = -FLT_MAX;
        y_values[local_index] = -FLT_MAX;
        z_values[local_index] = -FLT_MAX;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint pow = GROUP_SIZE / 2; pow > 0; pow >>= 1) {
        uint right = local_index + pow;

        if (local_index < pow) {
            x_values[local_index] = max(x_values[local_index], x_values[right]);
            y_values[local_index] = max(y_values[local_index], y_values[right]);
            z_values[local_index] = max(z_values[local_index], z_values[right]);
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (local_index == 0) {
        result_max_points[i / GROUP_SIZE * 3] = x_values[0];
        result_max_points[i / GROUP_SIZE * 3 + 1] = y_values[0];
        result_max_points[i / GROUP_SIZE * 3 + 2] = z_values[0];
    }
}

// перенес из cpu реализации
static inline uint expandBits(uint v)
{
    v = (v * 0x00010001u) & 0xFF0000FFu;
    v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u;
    v = (v * 0x00000005u) & 0x49249249u;

    return v;
}

__kernel void build_morton_codes(
    uint                  n,                  // кол-во треугольников
    __global const float* centroids,          // центроиды треугольников, длина 3*n
    __global const float* min_coords,         // начало отсчёта координат, длина 3
    __global const float* max_coords,         // конец отсчёта координат, длина 3
    __global uint*        result_face_ids,    // просто чтобы проинициализировать result_face_ids[i] = i
    __global uint*        result_morton_codes // результат: код Мортона для каждого из треугольников, длина n
) {
    const uint i = get_global_id(0);

    if (i >= n) {
        return;
    }

    result_face_ids[i] = i;

    // делаем числа от 0 до 1
    float dx = fmax(max_coords[0] - min_coords[0], EPS);
    float dy = fmax(max_coords[1] - min_coords[1], EPS);
    float dz = fmax(max_coords[2] - min_coords[2], EPS);
    float x = (centroids[3 * i + 0] - min_coords[0]) / dx;
    float y = (centroids[3 * i + 1] - min_coords[1]) / dy;
    float z = (centroids[3 * i + 2] - min_coords[2]) / dz;

    // делаем целые числа от 0 до 2^10-1
    uint xx = clamp(x * (1 << 10), 0.0f, 1023.0f);
    uint yy = clamp(y * (1 << 10), 0.0f, 1023.0f);
    uint zz = clamp(z * (1 << 10), 0.0f, 1023.0f);

    xx = expandBits(xx) << 2;
    yy = expandBits(yy) << 1;
    zz = expandBits(zz);

    result_morton_codes[i] = xx | yy | zz;
}

// Реализация моя из task06
__kernel void merge_sort(
    __global const uint* input_1,  // параметр сортировки
    __global const uint* input_2,  // второй параметр, переставляющийся вместе с первым
    __global       uint* output_1, // выход параметра 1
    __global       uint* output_2, // выход параметра 2
                   int  len,       // power of 2, len of each of current sorted parts
                   int  n          // кол-во треугольников
) {
    const unsigned int i = get_global_id(0);

    if (i >= n) {
        return;
    }

    uint result_len = len * 2;
    uint a_begin = (i / result_len) * result_len;
    __global const uint* a = input_1 + a_begin;
    if (a_begin + len >= n) {
        output_1[i] = input_1[i];
        output_2[i] = input_2[i];
        return;
    }

    __global const uint* b = a + len;
    uint a_len = len;
    uint b_len = min((uint)len, (uint)n - (a_begin + (uint)len));

    bool swapped = false;
    if (a_begin + len <= i) {
        swapped = true;
        __global const uint* q = a;
        a = b;
        b = q;

        uint w = a_len;
        a_len = b_len;
        b_len = w;
    }

    uint value_to_find = input_1[i];
    uint l = 0;
    uint r = b_len;
    while (l < r) {
        uint m = l + (r - l) / 2;
        if (b[m] < value_to_find || (swapped && b[m] <= value_to_find)) {
            l = m + 1;
        } else {
            r = m;
        }
    }

    uint our_index = i - (uint)(a - input_1);
    uint result_i = a_begin + l + our_index;
    output_1[result_i] = value_to_find;
    output_2[result_i] = input_2[i];
}

// Инициализирует листы LBVH-дерева, в том числе задаёт соответствие
// номер_треугольника_после_сортировки -> его_AABB, в том числе вычисляя AABB.
// i - номер листа LBVH. Также проставляет детей как max int.
__kernel void init_lbvh_leafs(
    uint                 n, // число треугольников
    __global const uint* face_id, // начальные номера треугольников, длина n
    __global const float* vertices, // вершины треугольников, на него ссылается faces
    __global const uint* faces, // вершины треугольников, длина 3*n 
    __global BVHNodeGPU* bvh_nodes // сюда проставлять AABB, длина 2*n-1
) {
    const uint i = get_global_id(0);

    if (i >= n) {
        return;
    }

    uint faceId = face_id[i];
    uint3 face = loadFace(faces, faceId);
    float3 a = loadVertex(vertices, face.x);
    float3 b = loadVertex(vertices, face.y);
    float3 c = loadVertex(vertices, face.z);

    __global AABBGPU* aabb_ptr = &bvh_nodes[i + (n - 1)].aabb;
    aabb_ptr->min_x = min(a.x, min(b.x, c.x));
    aabb_ptr->min_y = min(a.y, min(b.y, c.y));
    aabb_ptr->min_z = min(a.z, min(b.z, c.z));
    aabb_ptr->max_x = max(a.x, max(b.x, c.x));
    aabb_ptr->max_y = max(a.y, max(b.y, c.y));
    aabb_ptr->max_z = max(a.z, max(b.z, c.z));

    bvh_nodes[n - 1 + i].leftChildIndex  = 0xFFFFFFFFu;
    bvh_nodes[n - 1 + i].rightChildIndex = 0xFFFFFFFFu;
}
