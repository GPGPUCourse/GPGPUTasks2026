#include <libgpu/context.h>
#include <libgpu/work_size.h>
#include <libgpu/shared_device_buffer.h>

#include <libgpu/cuda/cu/common.cu>

#include "../shared_structs/camera_gpu_shared.h"
#include "../shared_structs/bvh_node_gpu_shared.h"
#include "../defines.h"
#include "helpers/rassert.cu"

#include "camera_helpers.cu"
#include "geometry_helpers.cu"
#include "random_helpers.cu"

// Slab test with a precomputed inverse direction.  Keeping the inverse in a
// register avoids three divisions for every visited BVH node.
__device__ __forceinline__ bool box_hit(
    const AABBGPU& box, const float3& origin, const float3& dir,
    const float3& inv_dir, float t_min, float t_max, float& t_near)
{
    float t0 = t_min;
    float t1 = t_max;

    if (fabsf(dir.x) < 1e-8f) {
        if (origin.x < box.min_x || origin.x > box.max_x) return false;
    } else {
        float a = (box.min_x - origin.x) * inv_dir.x;
        float b = (box.max_x - origin.x) * inv_dir.x;
        if (a > b) { float tmp = a; a = b; b = tmp; }
        t0 = fmaxf(t0, a);
        t1 = fminf(t1, b);
        if (t1 < t0) return false;
    }
    if (fabsf(dir.y) < 1e-8f) {
        if (origin.y < box.min_y || origin.y > box.max_y) return false;
    } else {
        float a = (box.min_y - origin.y) * inv_dir.y;
        float b = (box.max_y - origin.y) * inv_dir.y;
        if (a > b) { float tmp = a; a = b; b = tmp; }
        t0 = fmaxf(t0, a);
        t1 = fminf(t1, b);
        if (t1 < t0) return false;
    }
    if (fabsf(dir.z) < 1e-8f) {
        if (origin.z < box.min_z || origin.z > box.max_z) return false;
    } else {
        float a = (box.min_z - origin.z) * inv_dir.z;
        float b = (box.max_z - origin.z) * inv_dir.z;
        if (a > b) { float tmp = a; a = b; b = tmp; }
        t0 = fmaxf(t0, a);
        t1 = fminf(t1, b);
        if (t1 < t0) return false;
    }
    t_near = t0;
    return true;
}

__device__ __forceinline__ float3 inverse_dir(const float3& d)
{
    return make_float3(1.0f / d.x, 1.0f / d.y, 1.0f / d.z);
}

// Iterative closest-hit traversal.  The near child is visited first, which
// both improves culling and keeps the stack small on well-formed LBVHs.
__device__ bool bvh_closest_hit(
    const float3& orig, const float3& dir, const float3& inv_dir,
    const BVHNodeGPU* nodes, const unsigned int* leaf_tri_indices,
    unsigned int nfaces, const float* vertices, const unsigned int* faces,
    float t_min, float& out_t, int& out_face_id, float& out_u, float& out_v)
{
    int stack[32];
    int stack_size = 0;
    float root_near;
    if (!box_hit(nodes[0].aabb, orig, dir, inv_dir, t_min, FLT_MAX, root_near))
        return false;
    stack[stack_size++] = 0;
    float best_t = FLT_MAX;
    int best_face = -1;

    while (stack_size > 0) {
        unsigned int node_index = (unsigned int)stack[--stack_size];
        if (node_index >= nfaces - 1) {
            unsigned int face_index = leaf_tri_indices[node_index - (nfaces - 1)];
            uint3 face = loadFace(faces, face_index);
            float3 a = loadVertex(vertices, face.x);
            float3 b = loadVertex(vertices, face.y);
            float3 c = loadVertex(vertices, face.z);
            float t, u, v;
            if (intersect_ray_triangle(orig, dir, a, b, c,
                    t_min, best_t, false, t, u, v)) {
                best_t = t;
                best_face = (int)face_index;
                out_u = u;
                out_v = v;
            }
            continue;
        }

        unsigned int left = nodes[node_index].leftChildIndex;
        unsigned int right = nodes[node_index].rightChildIndex;
        float left_near = 0.0f, right_near = 0.0f;
        bool left_hit = box_hit(nodes[left].aabb, orig, dir, inv_dir,
            t_min, best_t, left_near);
        bool right_hit = box_hit(nodes[right].aabb, orig, dir, inv_dir,
            t_min, best_t, right_near);

        // Push the far child first so the near child is popped first.
        if (left_hit && right_hit) {
            if (left_near < right_near) {
                stack[stack_size++] = (int)right;
                stack[stack_size++] = (int)left;
            } else {
                stack[stack_size++] = (int)left;
                stack[stack_size++] = (int)right;
            }
        } else if (left_hit) {
            stack[stack_size++] = (int)left;
        } else if (right_hit) {
            stack[stack_size++] = (int)right;
        }
    }

    out_t = best_t;
    out_face_id = best_face;
    return best_face >= 0;
}

// Iterative any-hit traversal used by the ambient-occlusion rays.
__device__ bool any_hit_from(
    const float3& orig, const float3& dir,
    const float* vertices, const unsigned int* faces,
    const BVHNodeGPU* nodes, const unsigned int* leaf_tri_indices,
    unsigned int nfaces, int ignore_face)
{
    float3 inv_dir = inverse_dir(dir);
    int stack[32];
    int stack_size = 0;
    float root_near;
    if (!box_hit(nodes[0].aabb, orig, dir, inv_dir, 0.0f, FLT_MAX, root_near))
        return false;
    stack[stack_size++] = 0;

    while (stack_size > 0) {
        unsigned int node_index = (unsigned int)stack[--stack_size];
        if (node_index >= nfaces - 1) {
            unsigned int face_index = leaf_tri_indices[node_index - (nfaces - 1)];
            if ((int)face_index == ignore_face) continue;
            uint3 face = loadFace(faces, face_index);
            float3 a = loadVertex(vertices, face.x);
            float3 b = loadVertex(vertices, face.y);
            float3 c = loadVertex(vertices, face.z);
            float t, u, v;
            if (intersect_ray_triangle(orig, dir, a, b, c,
                    1e-4f, FLT_MAX, false, t, u, v)) return true;
            continue;
        }

        unsigned int left = nodes[node_index].leftChildIndex;
        unsigned int right = nodes[node_index].rightChildIndex;
        float left_near = 0.0f, right_near = 0.0f;
        bool left_hit = box_hit(nodes[left].aabb, orig, dir, inv_dir,
            0.0f, FLT_MAX, left_near);
        bool right_hit = box_hit(nodes[right].aabb, orig, dir, inv_dir,
            0.0f, FLT_MAX, right_near);
        if (left_hit && right_hit) {
            if (left_near < right_near) {
                stack[stack_size++] = (int)right;
                stack[stack_size++] = (int)left;
            } else {
                stack[stack_size++] = (int)left;
                stack[stack_size++] = (int)right;
            }
        } else if (left_hit) {
            stack[stack_size++] = (int)left;
        } else if (right_hit) {
            stack[stack_size++] = (int)right;
        }
    }
    return false;
}

__device__ inline void make_basis(const float3& n, float3& t, float3& b)
{
    float3 up = (fabsf(n.z) < 0.999f) ? make_float3(0.f, 0.f, 1.f) : make_float3(0.f, 1.f, 0.f);
    t = normalize_f3(cross_f3(up, n));
    b = cross_f3(n, t);
}

__global__ void ray_tracing_render_using_lbvh(
    const float* vertices, const unsigned int* faces,
    const BVHNodeGPU* bvh_nodes, const unsigned int* leaf_tri_indices,
    int* framebuffer_face_id, float* framebuffer_ambient_occlusion,
    CameraViewGPU* camera, unsigned int nfaces)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int j = blockIdx.y * blockDim.y + threadIdx.y;
    curassert(camera->magic_bits_guard == CAMERA_VIEW_GPU_MAGIC_BITS_GUARD, 946435342);
    if (i >= camera->K.width || j >= camera->K.height) return;

    float3 ray_origin, ray_direction;
    make_primary_ray(*camera, i + 0.5f, j + 0.5f, ray_origin, ray_direction);
    float3 inv_dir = inverse_dir(ray_direction);

    float t_best = FLT_MAX;
    float u_best = 0.0f, v_best = 0.0f;
    int face_id_best = -1;
    bvh_closest_hit(ray_origin, ray_direction, inv_dir,
        bvh_nodes, leaf_tri_indices, nfaces, vertices, faces,
        1e-6f, t_best, face_id_best, u_best, v_best);

    const unsigned int idx = j * camera->K.width + i;
    framebuffer_face_id[idx] = face_id_best;
    float ao = 1.0f;

    if (face_id_best >= 0) {
        uint3 f = loadFace(faces, face_id_best);
        float3 a = loadVertex(vertices, f.x);
        float3 b = loadVertex(vertices, f.y);
        float3 c = loadVertex(vertices, f.z);
        float3 e1 = make_float3(b.x - a.x, b.y - a.y, b.z - a.z);
        float3 e2 = make_float3(c.x - a.x, c.y - a.y, c.z - a.z);
        float3 normal = normalize_f3(cross_f3(e1, e2));
        if (dot3(normal, ray_direction) > 0.0f)
            normal = make_float3(-normal.x, -normal.y, -normal.z);

        float3 p = make_float3(ray_origin.x + t_best * ray_direction.x,
                               ray_origin.y + t_best * ray_direction.y,
                               ray_origin.z + t_best * ray_direction.z);
        float scale = fmaxf(length_f3(e1), length_f3(e2));
        float eps = 1e-3f * fmaxf(1.0f, scale);
        float3 po = make_float3(p.x + normal.x * eps,
                                p.y + normal.y * eps,
                                p.z + normal.z * eps);

        float3 tangent, bitangent;
        make_basis(normal, tangent, bitangent);
        union { float f32; uint32_t u32; } t_union;
        t_union.f32 = t_best;
        uint32_t rng = 0x9E3779B9u ^ idx ^ t_union.u32;

        int hits = 0;
        for (int s = 0; s < AO_SAMPLES; ++s) {
            float u1 = random01(rng);
            float u2 = random01(rng);
            float z = u1;
            float phi = 6.28318530718f * u2;
            float r = sqrtf(fmaxf(0.0f, 1.0f - z * z));
            float3 local = make_float3(r * cosf(phi), r * sinf(phi), z);
            float3 d = make_float3(
                tangent.x * local.x + bitangent.x * local.y + normal.x * local.z,
                tangent.y * local.x + bitangent.y * local.y + normal.y * local.z,
                tangent.z * local.x + bitangent.z * local.y + normal.z * local.z);
            if (any_hit_from(po, d, vertices, faces,
                    bvh_nodes, leaf_tri_indices, nfaces, face_id_best)) ++hits;
        }
        ao = 1.0f - (float)hits / (float)AO_SAMPLES;
    }
    framebuffer_ambient_occlusion[idx] = ao;
}

namespace cuda {
void ray_tracing_render_using_lbvh(const gpu::WorkSize& workSize,
    const gpu::gpu_mem_32f& vertices, const gpu::gpu_mem_32u& faces,
    const gpu::shared_device_buffer_typed<BVHNodeGPU>& bvhNodes,
    const gpu::gpu_mem_32u& leafTriIndices,
    gpu::gpu_mem_32i& framebuffer_face_id,
    gpu::gpu_mem_32f& framebuffer_ambient_occlusion,
    gpu::shared_device_buffer_typed<CameraViewGPU> camera,
    unsigned int nfaces)
{
    gpu::Context context;
    rassert(context.type() == gpu::Context::TypeCUDA, 34523543124312, context.type());
    cudaStream_t stream = context.cudaStream();
    ::ray_tracing_render_using_lbvh<<<workSize.cuGridSize(), workSize.cuBlockSize(), 0, stream>>>(
        vertices.cuptr(), faces.cuptr(), bvhNodes.cuptr(), leafTriIndices.cuptr(),
        framebuffer_face_id.cuptr(), framebuffer_ambient_occlusion.cuptr(),
        camera.cuptr(), nfaces);
    CUDA_CHECK_KERNEL_SYNC(stream);
}
} // namespace cuda
