#include "compress.h"
#include "gpu_helper.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace std;

static double now_ms() {
    using namespace chrono;
    return duration<double, milli>(steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
    int rows = argc > 1 ? atoi(argv[1]) : 4096;
    int cols = argc > 2 ? atoi(argv[2]) : 4096;
    Layout layout(rows, cols, 512, 512);

    vector<float> input(layout.num_elements());
    mt19937 rng(618);
    normal_distribution<float> normal(0.f, 0.02f);
    for (float& weight : input) {
        weight = normal(rng);
    }

    GpuBuffers* gpu = gpu_alloc(layout);
    gpu_upload_input(gpu, input.data(), layout);
    for (int run = 0; run < 2; run++) {
        double t0 = now_ms();
        gpu_compress(gpu, layout);
        gpu_sync();
        double t1 = now_ms();
        gpu_decompress(gpu, layout);
        gpu_sync();
        double t2 = now_ms();
        if (run == 1) {
            printf("GPU compress:   %8.3f ms\n", t1 - t0);
            printf("GPU decompress: %8.3f ms\n", t2 - t1);
        }
    }
    gpu_free(gpu);
    return 0;
}
