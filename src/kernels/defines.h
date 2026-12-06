#ifndef my_defines_vk // pragma once
#define my_defines_vk

#define GROUP_SIZE   1024
#define GROUP_SIZE_X 32
#define GROUP_SIZE_Y 32

#define WMMA_GROUP_SIZE_X 256
#define WMMA_GROUP_SIZE_Y 1
#define WMMA_WARPS_PER_BLOCK (WMMA_GROUP_SIZE_X / WARP_SIZE) // 256 / 32 = 8 warps per block

#define WARP_SIZE 32

#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 16

#define A_FRAG_SIZE (WMMA_M * WMMA_K)
#define B_FRAG_SIZE (WMMA_K * WMMA_N)

#define WMMA_A_BOX_DIM_X (WARP_SIZE / WMMA_K)
#define WMMA_A_BOX_DIM_Y (WARP_SIZE / WMMA_M)
#define WMMA_B_BOX_DIM_X (WARP_SIZE / WMMA_N)
#define WMMA_B_BOX_DIM_Y (WARP_SIZE / WMMA_K)
#define WMMA_C_BOX_DIM_X (WARP_SIZE / WMMA_N)
#define WMMA_C_BOX_DIM_Y (WARP_SIZE / WMMA_M)

#define A_BOX_WIDTH (WMMA_A_BOX_DIM_X * WMMA_K)
#define A_BOX_HEIGHT (WMMA_A_BOX_DIM_Y * WMMA_M)
#define B_BOX_WIDTH (WMMA_B_BOX_DIM_X * WMMA_N)
#define B_BOX_HEIGHT (WMMA_B_BOX_DIM_Y * WMMA_K)
#define C_BOX_WIDTH (WMMA_C_BOX_DIM_X * WMMA_N)
#define C_BOX_HEIGHT (WMMA_C_BOX_DIM_Y * WMMA_M)

#define A_BOX_SIZE (A_BOX_HEIGHT * A_BOX_WIDTH)
#define B_BOX_SIZE (B_BOX_HEIGHT * B_BOX_WIDTH)
#define C_BOX_SIZE (C_BOX_HEIGHT * C_BOX_WIDTH)

#define RASSERT_ENABLED 0 // disabled by default, enable for debug by changing 0 to 1, disable before performance evaluation/profiling/commiting

#endif // pragma once
