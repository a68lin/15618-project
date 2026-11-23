#include "bench_helper.h"
#include <cuda_runtime.h>

using namespace std;

void gpu_info(string* name, double* peak_gbps) {
    cudaDeviceProp props;
    cudaGetDeviceProperties(&props, 0);
    *name = props.name;
    *peak_gbps = 2.0 * props.memoryClockRate * 1e3 * (props.memoryBusWidth / 8) / 1e9;
}

void* gpu_host_alloc(size_t bytes) {
    void* ptr;
    cudaMallocHost(&ptr, bytes);
    return ptr;
}

void gpu_host_free(void* ptr) {
    cudaFreeHost(ptr);
}

void gpu_download_frames(GpuBuffers* gpu, uint8_t* frames, RowMeta& meta, const Layout& layout) {
    meta.min_weight.resize(layout.rows);
    meta.scale.resize(layout.rows);
    cudaMemcpy(frames, gpu->frames, layout.frames_bytes(), cudaMemcpyDeviceToHost);
    cudaMemcpy(meta.min_weight.data(), gpu->min_weight, layout.rows * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(meta.scale.data(), gpu->scale, layout.rows * sizeof(float), cudaMemcpyDeviceToHost);
}

void gpu_upload_frames(GpuBuffers* gpu, const uint8_t* frames, const RowMeta& meta, const Layout& layout) {
    cudaMemcpy(gpu->frames, frames, layout.frames_bytes(), cudaMemcpyHostToDevice);
    cudaMemcpy(gpu->min_weight, meta.min_weight.data(), layout.rows * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(gpu->scale, meta.scale.data(), layout.rows * sizeof(float), cudaMemcpyHostToDevice);
}

void gpu_download_output(GpuBuffers* gpu, float* output, const Layout& layout) {
    cudaMemcpy(output, gpu->output, layout.num_elements() * sizeof(float), cudaMemcpyDeviceToHost);
}

static cudaEvent_t timer_start, timer_stop;

void gpu_timer_start() {
    if (!timer_start) {
        cudaEventCreate(&timer_start);
        cudaEventCreate(&timer_stop);
    }
    cudaEventRecord(timer_start);
}

double gpu_timer_stop() {
    float ms;
    cudaEventRecord(timer_stop);
    cudaEventSynchronize(timer_stop);
    cudaEventElapsedTime(&ms, timer_start, timer_stop);
    return ms;
}
