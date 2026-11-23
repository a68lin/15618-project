#pragma once
#include "layout.h"

using namespace std;

struct GpuBuffers {
    float *input, *output, *min_weight, *scale;
    uint8_t* frames;
};

GpuBuffers* gpu_alloc(const Layout& layout);
void gpu_free(GpuBuffers* gpu);
void gpu_upload_input(GpuBuffers* gpu, const float* input, const Layout& layout);
void gpu_sync();
