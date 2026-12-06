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
    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, __half, wmma::row_major> a_frag[WMMA_A_BOX_DIM_Y][WMMA_A_BOX_DIM_X];
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, __half, wmma::row_major> b_frag[WMMA_B_BOX_DIM_Y][WMMA_B_BOX_DIM_X];
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> acc_frag[WMMA_A_BOX_DIM_Y][WMMA_B_BOX_DIM_X];
    
    // Warp index within the block
    int warp_id = threadIdx.x / WARP_SIZE; 
    // Lane index within the warp
    int lane_id = threadIdx.x % WARP_SIZE;

    // for future casting from float to half within shared memory
    // size should be 32 x 32
    __shared__ __align__(32) __half a_half[WMMA_A_BOX_DIM_Y * WMMA_M][WMMA_A_BOX_DIM_X * WMMA_K];
    // size should be 32 x 32 x WMMA_WARPS_PER_BLOCK
    __shared__ __align__(32) __half b_half[WMMA_WARPS_PER_BLOCK][WMMA_B_BOX_DIM_Y][WMMA_B_BOX_DIM_X][WMMA_K][WMMA_N];

    // Initialize the outputs to zero
    #pragma unroll
    for (int i = 0; i < WMMA_A_BOX_DIM_Y; ++i) {
        for (int j = 0; j < WMMA_B_BOX_DIM_X; ++j) {
            wmma::fill_fragment(acc_frag[i][j], 0.0f);
        }
    }

    // Compute the tile indices (works because we launch (BLOCK_SIZE, 1, ...) and 'FULL_X_DIM' % BLOCK_SIZE == 0)
    int box_row = (blockIdx.y * blockDim.y + threadIdx.y);
    int box_col = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;

    // left up (e.g. for 16 x 16 we have 2 x 2 box of boxes and this indice is for left up one)
    int tile_row = box_row * WMMA_A_BOX_DIM_Y;
    int tile_col = box_col * WMMA_B_BOX_DIM_X;

    // Compute the starting row and column for this tile
    int row_start = tile_row * WMMA_M;
    int col_start = tile_col * WMMA_N;

    // Compute result tile for matrix c by accumulating results into acc_frag
    // =====================================
    for (int i = 0; i < k / (WMMA_K * WMMA_A_BOX_DIM_X); ++i) {
        // check if the tile is within the bounds of the matrices
        if (row_start + WMMA_M * WMMA_A_BOX_DIM_Y <= h && col_start + WMMA_N * WMMA_B_BOX_DIM_X <= w) {
            // one step of the matrix multiplication: load a and b tiles, multiply and accumulate into acc_frag

            // i_start is the starting index for the current tile in the k dimension
            // should be i x WARP_SIZE
            int i_start = i * WMMA_K * WMMA_A_BOX_DIM_X;

            // Load a and b tiles into shared memory and cast to half precision
            // ---------------------------------------------------
            // Load a tile into shared memory by all thread block
            constexpr int A_WIDTH = WMMA_K * WMMA_A_BOX_DIM_X;           // should be 32
            constexpr int A_SIZE =  WMMA_M * WMMA_A_BOX_DIM_Y * A_WIDTH; // should be 32 x 32
            for (int pos = threadIdx.x; pos < A_SIZE; pos += blockDim.x) {
                int row = pos / A_WIDTH;
                int col = pos % A_WIDTH;

                a_half[row][col] = __float2half(a[(row_start + row) * k + (i_start + col)]);
            }

            __syncthreads();

            // Load b tile into shared memory for this warp
            constexpr int B_WIDTH = WMMA_N * WMMA_B_BOX_DIM_X;           // should be 32
            constexpr int B_SIZE =  WMMA_K * WMMA_B_BOX_DIM_Y * B_WIDTH; // should be 32 x 32
            for (int pos = lane_id; pos < B_SIZE; pos += WARP_SIZE) {
                int row = pos / B_WIDTH;
                int col = pos % B_WIDTH;
                int B_tile_row = row / WMMA_K;
                int B_tile_col = col / WMMA_N;

                b_half[warp_id][B_tile_row][B_tile_col][row % WMMA_K][col % WMMA_N] = __float2half(b[(i_start + row) * w + (col_start + col)]);
            }
            // ---------------------------------------------------

            // Ensure all threads have finished loading data into shared memory
            // __syncthreads();
            __syncwarp();

            #pragma unroll
            for (int i = 0; i < WMMA_A_BOX_DIM_Y; ++i) {
                for (int j = 0; j < WMMA_B_BOX_DIM_X; ++j) {
                    for (int l = 0; l < WMMA_A_BOX_DIM_X; ++l) {
                        // calculate a_half offsets
                        const int row_offset = i * WMMA_M;
                        const int col_offset = l * WMMA_K;

                        // Load the casted to 'half' tiles into WMMA fragments
                        wmma::load_matrix_sync(a_frag[i][l], &a_half[row_offset][col_offset], A_WIDTH);
                        wmma::load_matrix_sync(b_frag[l][j], &b_half[warp_id][l][j][0][0], WMMA_N);
                        
                        // Perform the matrix multiplication and accumulate the result into acc_frag
                        wmma::mma_sync(acc_frag[i][j], a_frag[i][l], b_frag[l][j], acc_frag[i][j]);

                        // if (!(i == WMMA_A_BOX_DIM_Y-1 && j == WMMA_B_BOX_DIM_X-1 && l == WMMA_A_BOX_DIM_X-1)) {
                        //     __syncwarp();
                        // }
                    }
                }
            }

            // Ensure all threads have finished the multiplication before moving to the next tile
            if (!(i == (k / (WMMA_K * WMMA_A_BOX_DIM_X))-1)) {
                __syncthreads();
            }
        }
    }
    // =====================================


    // Store accumulated result to global memory
    if (row_start + WMMA_M * WMMA_A_BOX_DIM_Y <= h && col_start + WMMA_N * WMMA_B_BOX_DIM_X <= w) {
        int row_start = tile_row * WMMA_M;
        int col_start = tile_col * WMMA_N;

        #pragma unroll
        for (int i = 0; i < WMMA_A_BOX_DIM_Y; ++i) {
            for (int j = 0; j < WMMA_B_BOX_DIM_X; ++j) {
                int row = row_start + i * WMMA_M;
                int col = col_start + j * WMMA_N;
                
                wmma::store_matrix_sync(c + w * row + col, acc_frag[i][j], w, wmma::mem_row_major);
                
                // if (!(i == WMMA_A_BOX_DIM_Y-1 && j == WMMA_B_BOX_DIM_X-1)) {
                //     __syncwarp();
                // }
            }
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
    ::matrix_multiply_wmma<<<workSize.cuGridSize(), workSize.cuBlockSize(), 0, stream>>>(a.cuptr(), b.cuptr(), c.cuptr(), w, h, k);
    CUDA_CHECK_KERNEL(stream);
}
} // namespace cuda
