#pragma once
#include "layout.h"
#include "gpu_helper.h"

using namespace std;

constexpr int GPU_BLOCK_SIZE = 256;

void cpu_compress(const float* input, const Layout& layout, uint8_t* frames, RowMeta& meta);
void cpu_decompress(const uint8_t* frames, const RowMeta& meta, const Layout& layout, float* output);

void gpu_compress(GpuBuffers* gpu, const Layout& layout);
void gpu_decompress(GpuBuffers* gpu, const Layout& layout);
