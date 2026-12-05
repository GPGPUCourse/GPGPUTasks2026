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
    // TODO 020 Это добровольное задание за супер-пупер-баллы престижа сверх нормы
    // COMMENTS ARE PROVIDED WITH AI AUTO-SUMPLEMENT BY CLICKING TAB AFTER PARTIAL COMMENT IS TYPED
    // allocate fragments for a, b, and c
    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, __half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, __half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> acc_frag;
    
    int warp_id = threadIdx.x / WARP_SIZE; // Warp index within the block

    // for future casting from float to half within shared memory
    __shared__ __align__(32) __half a_half[WMMA_WARPS_PER_BLOCK][WMMA_M * WMMA_K];
    __shared__ __align__(32) __half b_half[WMMA_WARPS_PER_BLOCK][WMMA_K * WMMA_N];

    // Initialize the output to zero
    wmma::fill_fragment(acc_frag, 0.0f);

    // Compute the tile indices (works because we launch (BLOCK_SIZE, 1, ...) and 'FULL_X_DIM' % BLOCK_SIZE == 0)
    int tile_row = blockIdx.y * blockDim.y + threadIdx.y;
    int tile_col = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;

    // Compute the starting row and column for this tile
    int row_start = tile_row * WMMA_M;
    int col_start = tile_col * WMMA_N;

    // Compute result tile for matrix c by accumulating results into acc_frag
    // =====================================
    for (int i = 0; i < k / WMMA_K; ++i) {
        // check if the tile is within the bounds of the matrices
        if (row_start + WMMA_M <= h && col_start + WMMA_N <= w) {
            // one step of the matrix multiplication: load a and b tiles, multiply and accumulate into acc_frag

            // i_start is the starting index for the current tile in the k dimension
            int i_start = i * WMMA_K;

            // Load a and b tiles into shared memory and cast to half precision
            for (int j = 0; j < WMMA_M * WMMA_K; ++j) {
                int row = j / WMMA_K;
                int col = j % WMMA_K;
                a_half[warp_id][j] = __float2half(a[(row_start + row) * k + (i_start + col)]);
            }
            for (int j = 0; j < WMMA_K * WMMA_N; ++j) {
                int row = j / WMMA_N;
                int col = j % WMMA_N;
                b_half[warp_id][j] = __float2half(b[(i_start + row) * w + (col_start + col)]);
            }

            // Ensure all threads have finished loading data into shared memory
            __syncwarp();

            // Load the casted to 'half' tiles into WMMA fragments
            wmma::load_matrix_sync(a_frag, a_half[warp_id], WMMA_K);
            wmma::load_matrix_sync(b_frag, b_half[warp_id], WMMA_N);
            
            // Perform the matrix multiplication and accumulate the result into acc_frag
            wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);

            // Ensure all threads have finished the multiplication before moving to the next tile
            __syncwarp();
        }
    }
    // =====================================


    // Store accumulated result to global memory
    if (row_start + WMMA_M <= h && col_start + WMMA_N <= w) {
        wmma::store_matrix_sync(c + w * row_start + col_start, acc_frag, w, wmma::mem_row_major);
    }
}

namespace cuda {
void matrix_multiply_wmma(const gpu::WorkSize &workSize,
            const gpu::gpu_mem_32f &a, const gpu::gpu_mem_32f &b, gpu::gpu_mem_32f &c, unsigned int w, unsigned int h, unsigned int k)
{
    gpu::Context context;
    rassert(context.type() == gpu::Context::TypeCUDA, 34523543124312, context.type());
    cudaStream_t stream = context.cudaStream();
    ::matrix_multiply_wmma<<<workSize.cuGridSize(), workSize.cuBlockSize(), 0, stream>>>(a.cuptr(), b.cuptr(), c.cuptr(), w, h, k);
    CUDA_CHECK_KERNEL(stream);
}
} // namespace cuda
