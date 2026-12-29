#pragma once

namespace scan {

constexpr unsigned threads = 256;
constexpr unsigned vectorsPerThread = 4;
constexpr unsigned tileSize = threads * vectorsPerThread * 4;

// One atomic word contains both the state and the full 32-bit sum.
using Descriptor = unsigned long long;

__global__ void inclusiveScan(const unsigned* input, unsigned* output, unsigned n, Descriptor* workspace);

} // namespace scan
