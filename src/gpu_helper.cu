#include "gpu_helper.h"
#include <cuda_runtime.h>

using namespace std;

GpuBuffers* gpu_alloc(const Layout& layout) {
    GpuBuffers* gpu = new GpuBuffers;
    cudaMalloc(&gpu->input, layout.num_elements() * sizeof(float));
    cudaMalloc(&gpu->output, layout.num_elements() * sizeof(float));
    cudaMalloc(&gpu->frames, layout.frames_bytes());
    cudaMalloc(&gpu->min_weight, layout.rows * sizeof(float));
    cudaMalloc(&gpu->scale, layout.rows * sizeof(float));
    return gpu;
}

void gpu_free(GpuBuffers* gpu) {
    cudaFree(gpu->input);
    cudaFree(gpu->output);
    cudaFree(gpu->frames);
    cudaFree(gpu->min_weight);
    cudaFree(gpu->scale);
    delete gpu;
}

void gpu_upload_input(GpuBuffers* gpu, const float* input, const Layout& layout) {
    cudaMemcpy(gpu->input, input, layout.num_elements() * sizeof(float), cudaMemcpyHostToDevice);
}

void gpu_sync() {
    cudaDeviceSynchronize();
}
