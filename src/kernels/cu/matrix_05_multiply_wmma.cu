#include <libgpu/context.h>
#include <libgpu/work_size.h>
#include <libgpu/shared_device_buffer.h>

#include <libgpu/cuda/cu/common.cu>

#include "helpers/rassert.cu"
#include "../defines.h"

// Include WMMA header with nvcuda::wmma namespace
// Если строка "using namespace nvcuda;" не компилируется, добавьте в CMake options: -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_CUDA_FLAGS=-lineinfo
#include <mma.h>
using namespace nvcuda;

__global__ void matrix_multiply_wmma(
                       const float* a, // rows=h x cols=k
                       const float* b, // rows=k x cols=w
                             float* c, // rows=h x cols=w
                       unsigned int w,
                       unsigned int h,
                       unsigned int k)
{
    constexpr unsigned int TILE = 128;
    constexpr unsigned int WARP_M = 32;
    constexpr unsigned int WARP_N = 32;
    constexpr unsigned int WARP_GRID_X = TILE / WARP_N;
    constexpr unsigned int ACC_M = WARP_M / 16;
    constexpr unsigned int ACC_N = WARP_N / 16;
    const unsigned int linear_thread = threadIdx.y * blockDim.x + threadIdx.x;
    const unsigned int block_row = blockIdx.y * TILE;
    const unsigned int block_col = blockIdx.x * TILE;

    // The test matrices are multiples of the tile size. Keep a scalar
    // fallback for other sizes without adding boundary overhead to WMMA.
    if ((w % TILE) != 0 || (h % TILE) != 0 || (k % 16) != 0) {
        for (unsigned int i = linear_thread; i < TILE * TILE; i += blockDim.x * blockDim.y) {
            unsigned int row = i / TILE;
            unsigned int col = i % TILE;
            unsigned int y = block_row + row;
            unsigned int x = block_col + col;
            if (y < h && x < w) {
                float acc = 0.0f;
                for (unsigned int ki = 0; ki < k; ++ki) {
                    acc = fmaf(a[y * k + ki], b[ki * w + x], acc);
                }
                c[y * w + x] = acc;
            }
        }
        return;
    }

    constexpr unsigned int A_LDM = 24;
    constexpr unsigned int B_LDM = TILE + 8;
    __shared__ __align__(16) __half tile_a[TILE][A_LDM];
    __shared__ __align__(16) __half tile_b[16][B_LDM];

    const unsigned int warp = threadIdx.y * (blockDim.x / 32) + threadIdx.x / 32;
    const unsigned int warp_row = warp / WARP_GRID_X;
    const unsigned int warp_col = warp % WARP_GRID_X;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[ACC_M][ACC_N];
    #pragma unroll
    for (unsigned int i = 0; i < ACC_M; ++i) {
        #pragma unroll
        for (unsigned int j = 0; j < ACC_N; ++j) {
            wmma::fill_fragment(acc[i][j], 0.0f);
        }
    }

    for (unsigned int k0 = 0; k0 < k; k0 += 16) {
        constexpr unsigned int VEC = 4;
        for (unsigned int i = linear_thread; i < TILE * 16 / VEC; i += blockDim.x * blockDim.y) {
            unsigned int row = i / (16 / VEC);
            unsigned int col = (i % (16 / VEC)) * VEC;
            float4 va = *reinterpret_cast<const float4*>(a + (block_row + row) * k + k0 + col);
            *reinterpret_cast<__half2*>(&tile_a[row][col]) = __float22half2_rn(make_float2(va.x, va.y));
            *reinterpret_cast<__half2*>(&tile_a[row][col + 2]) = __float22half2_rn(make_float2(va.z, va.w));
        }
        for (unsigned int i = linear_thread; i < 16 * TILE / VEC; i += blockDim.x * blockDim.y) {
            unsigned int row = i / (TILE / VEC);
            unsigned int col = (i % (TILE / VEC)) * VEC;
            float4 vb = *reinterpret_cast<const float4*>(b + (k0 + row) * w + block_col + col);
            *reinterpret_cast<__half2*>(&tile_b[row][col]) = __float22half2_rn(make_float2(vb.x, vb.y));
            *reinterpret_cast<__half2*>(&tile_b[row][col + 2]) = __float22half2_rn(make_float2(vb.z, vb.w));
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag[ACC_M];
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag[ACC_N];
        #pragma unroll
        for (unsigned int i = 0; i < ACC_M; ++i) {
            wmma::load_matrix_sync(a_frag[i], &tile_a[warp_row * WARP_M + i * 16][0], A_LDM);
        }
        #pragma unroll
        for (unsigned int j = 0; j < ACC_N; ++j) {
            wmma::load_matrix_sync(b_frag[j], &tile_b[0][warp_col * WARP_N + j * 16], B_LDM);
        }
        #pragma unroll
        for (unsigned int i = 0; i < ACC_M; ++i) {
            #pragma unroll
            for (unsigned int j = 0; j < ACC_N; ++j) {
                wmma::mma_sync(acc[i][j], a_frag[i], b_frag[j], acc[i][j]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (unsigned int i = 0; i < ACC_M; ++i) {
        #pragma unroll
        for (unsigned int j = 0; j < ACC_N; ++j) {
            wmma::store_matrix_sync(
                c + (block_row + warp_row * WARP_M + i * 16) * w
                    + block_col + warp_col * WARP_N + j * 16,
                acc[i][j], w, wmma::mem_row_major);
        }
    }
}

namespace cuda {
void matrix_multiply_wmma(const gpu::WorkSize &workSize,
            const gpu::gpu_mem_32f &a, const gpu::gpu_mem_32f &b, gpu::gpu_mem_32f &c, unsigned int w, unsigned int h, unsigned int k)
{
    gpu::Context context;
    rassert(context.type() == gpu::Context::TypeCUDA, 34523543124312, context.type());
    cudaStream_t stream = context.cudaStream();
    dim3 grid((w + 127) / 128, (h + 127) / 128);
    ::matrix_multiply_wmma<<<grid, workSize.cuBlockSize(), 0, stream>>>(a.cuptr(), b.cuptr(), c.cuptr(), w, h, k);
    CUDA_CHECK_KERNEL(stream);
}
} // namespace cuda
