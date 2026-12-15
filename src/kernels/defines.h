#ifndef my_defines_vk // pragma once
#define my_defines_vk

#define GROUP_SIZE   256
#define GROUP_SIZE_X 16
#define GROUP_SIZE_Y 16

#define RADIX_BITS 4
#define RADIX_BUCKETS (1 << RADIX_BITS)
#define RADIX_GROUP_SIZE 128
#define RADIX_KEYS_PER_ITEM 8
#define RADIX_BLOCK_SIZE (RADIX_GROUP_SIZE * RADIX_KEYS_PER_ITEM)
#define RADIX_SCAN_BLOCK_SIZE (2 * GROUP_SIZE)

#define RASSERT_ENABLED 0 // disabled by default, enable for debug by changing 0 to 1, disable before performance evaluation/profiling/commiting

#endif // pragma once
