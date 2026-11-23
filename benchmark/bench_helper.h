#pragma once
#include "gpu_helper.h"
#include <string>

using namespace std;

void gpu_info(string* name, double* peak_gbps);
void* gpu_host_alloc(size_t bytes);
void gpu_host_free(void* ptr);

void gpu_download_frames(GpuBuffers* gpu, uint8_t* frames, RowMeta& meta, const Layout& layout);
void gpu_upload_frames(GpuBuffers* gpu, const uint8_t* frames, const RowMeta& meta, const Layout& layout);
void gpu_download_output(GpuBuffers* gpu, float* output, const Layout& layout);

void gpu_timer_start();
double gpu_timer_stop();
