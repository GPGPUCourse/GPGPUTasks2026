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

    // flags shows whether fragment was loaded or not; will be filled later
    bool a_frag_loaded[WMMA_A_BOX_DIM_Y][WMMA_A_BOX_DIM_X];
    bool b_frag_loaded[WMMA_B_BOX_DIM_Y][WMMA_B_BOX_DIM_X];

    // Warp index within the block
    const int warp_id = threadIdx.x / WARP_SIZE;
    // Lane index within the warp
    const int lane_id = threadIdx.x % WARP_SIZE;

    // shared memory paddings to avoid bank conflicts
    // number of elements to shift to avoid bank conflicts for a given row
    constexpr int A_SHMEM_SHIFT = WMMA_K;
    constexpr int B_SHMEM_SHIFT = WMMA_N;
    // number of elements to add to avoid bank conflicts for all rows in the box
    constexpr int A_SHMEM_PADDING = WMMA_K * WMMA_A_BOX_DIM_Y;
    constexpr int B_SHMEM_PADDING = WMMA_N * WMMA_B_BOX_DIM_Y;

    // for future casting from float to half within shared memory
    // size should be  32 x 32 + 16 x 2
    __shared__ __align__(WARP_SIZE) __half a_half[A_BOX_HEIGHT * A_BOX_WIDTH + A_SHMEM_PADDING];
    // size should be (32 x 32 + 16 x 2) x WMMA_WARPS_PER_BLOCK
    __shared__ __align__(WARP_SIZE) __half b_half[WMMA_WARPS_PER_BLOCK][B_BOX_HEIGHT * B_BOX_WIDTH + B_SHMEM_PADDING];

    // Initialize the outputs to zero
    #pragma unroll
    for (int i = 0; i < WMMA_A_BOX_DIM_Y; ++i) {
        for (int j = 0; j < WMMA_B_BOX_DIM_X; ++j) {
            wmma::fill_fragment(acc_frag[i][j], 0.0f);
        }
    }

    // Compute the tile indices (works because we launch (BLOCK_SIZE, 1, ...) and 'FULL_X_DIM' % BLOCK_SIZE == 0)
    const int box_row = (blockIdx.y * blockDim.y + threadIdx.y);
    const int box_col = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;

    // left up (e.g. for 16 x 16 we have 2 x 2 box of boxes and this indice is for left up one)
    const int tile_row = box_row * WMMA_A_BOX_DIM_Y;
    const int tile_col = box_col * WMMA_B_BOX_DIM_X;

    // Compute the starting row and column for this tile
    const int row_start = tile_row * WMMA_M;
    const int col_start = tile_col * WMMA_N;

    // Compute result tile for matrix c by accumulating results into acc_frag
    // =====================================
    for (int i = 0; i < k / (WMMA_K * WMMA_A_BOX_DIM_X); ++i) {
        // check if the tile is within the bounds of the matrices
        if (row_start + WMMA_M * WMMA_A_BOX_DIM_Y <= h && col_start + WMMA_N * WMMA_B_BOX_DIM_X <= w) {
            // one step of the matrix multiplication: load a and b tiles, multiply and accumulate into acc_frag

            // i_start is the starting index for the current tile in the k dimension
            // should be i x WARP_SIZE
            const int i_start = i * WMMA_K * WMMA_A_BOX_DIM_X;

            // Load a and b tiles into shared memory and cast to half precision
            // ---------------------------------------------------
            // Load a tile into shared memory by all thread block
            for (int pos = threadIdx.x; pos < A_BOX_SIZE; pos += blockDim.x) {
                // row and column of the current element in the box
                const int row = pos / A_BOX_WIDTH;
                const int col = pos % A_BOX_WIDTH;

                // row and column of the current fragment in the box
                const int box_row_by_frags = row / WMMA_M;
                const int box_col_by_frags = col / WMMA_K;

                // row and column of the current element in the fragment
                const int frag_row = row % WMMA_M;
                const int frag_col = col % WMMA_K;

                // total number of elements in the previous fragments
                const int prev_frags_total = box_row_by_frags * A_BOX_WIDTH * WMMA_M + box_col_by_frags * A_FRAG_SIZE;
                // position of the current element in the current fragment
                const int cur_frag_pos = frag_row * WMMA_K + frag_col;
                // padding of the current fragment in the shared memory
                const int acc_padding = (box_row_by_frags + box_col_by_frags) * A_SHMEM_SHIFT;

                // offset of the current element in the shared memory
                const int offset = prev_frags_total + cur_frag_pos + acc_padding;

                // load the element into shared memory
                a_half[offset] = __float2half(a[(row_start + row) * k + (i_start + col)]);
            }

            __syncthreads();

            // Load b tile into shared memory for this warp
            for (int pos = lane_id; pos < B_BOX_SIZE; pos += WARP_SIZE) {
                // row and column of the current element in the box
                const int row = pos / B_BOX_WIDTH;
                const int col = pos % B_BOX_WIDTH;

                // row and column of the current fragment in the box
                const int box_row_by_frags = row / WMMA_K;
                const int box_col_by_frags = col / WMMA_N;

                // row and column of the current element in the fragment
                const int frag_row = row % WMMA_K;
                const int frag_col = col % WMMA_N;

                // offset of the current element in the shared memory
                const int prev_frags_total = box_row_by_frags * B_BOX_WIDTH * WMMA_K + box_col_by_frags * B_FRAG_SIZE;
                // position of the current element in the current fragment
                const int cur_frag_pos = frag_row * WMMA_N + frag_col;
                // padding of the current fragment in the shared memory
                const int acc_padding = (box_row_by_frags + box_col_by_frags) * B_SHMEM_SHIFT;

                // offset of the current element in the shared memory
                const int offset = prev_frags_total + cur_frag_pos + acc_padding;

                // load the element into shared memory
                b_half[warp_id][offset] = __float2half(b[(i_start + row) * w + (col_start + col)]);
            }
            // ---------------------------------------------------

            // Ensure all threads have finished loading data into shared memory
            // __syncthreads();
            __syncwarp();

            // fill them with falses
            for (int i = 0; i < WMMA_A_BOX_DIM_Y; ++i)
                for (int j = 0; j < WMMA_A_BOX_DIM_X; ++j)
                    a_frag_loaded[i][j] = 0;
            for (int i = 0; i < WMMA_B_BOX_DIM_Y; ++i)
                for (int j = 0; j < WMMA_B_BOX_DIM_X; ++j)
                    b_frag_loaded[i][j] = 0;

            // Perform all the matrix multiplications and accumulate the results into acc_frag
            #pragma unroll
            for (int i = 0; i < WMMA_A_BOX_DIM_Y; ++i) {
                for (int j = 0; j < WMMA_B_BOX_DIM_X; ++j) {
                    for (int l = 0; l < WMMA_A_BOX_DIM_X; ++l) {
                        if (!a_frag_loaded[i][l]) {
                            // padding of the current fragment in the shared memory
                            const int acc_padding = (i + l) * A_SHMEM_SHIFT;
                            // calculate a_half offset
                            const int offset = (i * WMMA_A_BOX_DIM_X + l) * A_FRAG_SIZE + acc_padding;

                            // Load the casted to 'half' A box tile into WMMA fragments
                            wmma::load_matrix_sync(a_frag[i][l], &a_half[offset], WMMA_K);

                            // mark as loaded
                            a_frag_loaded[i][l] = true;
                        }

                        if (!b_frag_loaded[l][j]) {
                            // padding of the current fragment in the shared memory
                            const int acc_padding = (l + j) * B_SHMEM_SHIFT;
                            // calculate b_half offsets
                            const int offset = (l * WMMA_B_BOX_DIM_X + j) * B_FRAG_SIZE + acc_padding;

                            // Load the casted to 'half' A box tile into WMMA fragments
                            wmma::load_matrix_sync(b_frag[l][j], &b_half[warp_id][offset], WMMA_N);

                            // mark as loaded
                            b_frag_loaded[l][j] = true;
                        }

                        // Perform the matrix multiplication and accumulate the result into acc_frag
                        wmma::mma_sync(acc_frag[i][j], a_frag[i][l], b_frag[l][j], acc_frag[i][j]);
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
        const int row_start = tile_row * WMMA_M;
        const int col_start = tile_col * WMMA_N;

        float* res_buf = reinterpret_cast<float*>(b_half[warp_id]);

        #pragma unroll
        for (int i = 0; i < WMMA_A_BOX_DIM_Y; ++i) {
            __syncwarp();

            #pragma unroll
            for (int j = 0; j < WMMA_B_BOX_DIM_X; ++j) {
                wmma::store_matrix_sync(&res_buf[j * WMMA_N], acc_frag[i][j], C_BOX_WIDTH, wmma::mem_row_major);
            }

            __syncwarp();

            for (int pos = lane_id; pos < WMMA_M * C_BOX_WIDTH; pos += WARP_SIZE) {
                const int row = pos / C_BOX_WIDTH;
                const int col = pos % C_BOX_WIDTH;

                const int global_row = row_start + i * WMMA_M + row;
                const int global_col = col_start + col;

                c[w * global_row + global_col] = res_buf[pos];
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
