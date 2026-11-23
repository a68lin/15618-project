#include "codec.h"
#include "compress.h"
#include "bench_helper.h"

#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <sys/stat.h>

using namespace std;

static double now_ms() {
    using namespace chrono;
    return duration<double, milli>(steady_clock::now().time_since_epoch()).count();
}

struct Err { double rmse, maxabs, snr_db; };
static Err error_stats(const float* original, const float* reconstructed, size_t count) {
    double sum_sq_error = 0, sum_sq_signal = 0, max_abs_error = 0;
    for (size_t i = 0; i < count; i++) {
        double diff = (double)original[i] - reconstructed[i];
        sum_sq_error += diff * diff;
        sum_sq_signal += (double)original[i] * original[i];
        max_abs_error = max(max_abs_error, fabs(diff));
    }
    return {sqrt(sum_sq_error / count), max_abs_error,
            10 * log10(sum_sq_signal / max(sum_sq_error, 1e-300))};
}

static double median(vector<double> values) {
    sort(values.begin(), values.end());
    return values.empty() ? 0 : values[values.size() / 2];
}

int main(int argc, char** argv) {
    int rows = 4096, cols = 4096, frame_height = 512, frame_width = 512, iters = 20, codec = 0, qp = 4;
    string dist = "llm", input_path, preset = "fast", csv_path;
    for (int i = 1; i + 1 < argc; i += 2) {
        string key = argv[i], value = argv[i + 1];
        if (key == "--rows") rows = atoi(value.c_str());
        else if (key == "--cols") cols = atoi(value.c_str());
        else if (key == "--fh") frame_height = atoi(value.c_str());
        else if (key == "--fw") frame_width = atoi(value.c_str());
        else if (key == "--iters") iters = atoi(value.c_str());
        else if (key == "--codec") codec = atoi(value.c_str());
        else if (key == "--qp") qp = atoi(value.c_str());
        else if (key == "--dist") dist = value;
        else if (key == "--input") input_path = value;
        else if (key == "--preset") preset = value;
        else if (key == "--csv") csv_path = value;
        else {
            fprintf(stderr, "unknown arg %s\n", key.c_str());
            return 2;
        }
    }
    Layout layout(rows, cols, frame_height, frame_width);
    const size_t num_weights = layout.num_elements();
    const double input_bytes = num_weights * sizeof(float);
    printf("== tensor %d x %d (%.1f MB fp32), frames %dx%d, %zu frames, dist=%s\n", layout.rows,
           layout.cols, input_bytes / 1e6, layout.frame_width, layout.frame_height, layout.num_frames(),
           input_path.empty() ? dist.c_str() : input_path.c_str());
    string gpu_name;
    double peak_gbps;
    gpu_info(&gpu_name, &peak_gbps);
    float* input = (float*)gpu_host_alloc(num_weights * sizeof(float));
    uint8_t* frames = (uint8_t*)gpu_host_alloc(layout.frames_bytes());
    if (!input_path.empty()) {
        FILE* file = fopen(input_path.c_str(), "rb");
        if (!file) {
            perror("input");
            return 2;
        }
        if (fread(input, sizeof(float), num_weights, file) != num_weights) {
            fprintf(stderr, "short input\n");
            return 2;
        }
        fclose(file);
    } else {
        mt19937 rng(618);
        normal_distribution<float> normal(0.f, 1.f);
        lognormal_distribution<float> row_std_dist(-3.5f, 0.4f);
        uniform_real_distribution<float> uniform(0.f, 1.f);
        for (int row = 0; row < layout.rows; row++) {
            float row_std = dist == "gauss" ? 0.02f : row_std_dist(rng);
            for (int col = 0; col < layout.cols; col++) {
                float weight = normal(rng) * row_std;
                if (dist == "llm" && uniform(rng) < 1e-4f) weight *= 20.f;
                input[row * layout.cols + col] = weight;
            }
        }
    }
    vector<uint8_t> ref_frames(layout.frames_bytes());
    vector<float> ref_output(num_weights), output(num_weights);
    RowMeta ref_meta, gpu_meta;
    const double min_bytes = input_bytes + layout.frames_bytes() + layout.rows * 2 * sizeof(float);
    int fail = 0;
    FILE* csv = nullptr;
    if (!csv_path.empty()) {
        struct stat file_stat;
        bool fresh = stat(csv_path.c_str(), &file_stat) != 0;
        csv = fopen(csv_path.c_str(), "a");
        if (fresh) fprintf(csv, "impl,rows,cols,fh,fw,h2d_ms,kernel_ms,d2h_ms,end2end_ms,decomp_ms,device,gbps,dec_gbps\n");
    }
    double cpu_ms = 1e30, cpu_decomp_ms = 1e30;
    for (int i = 0; i < 3; i++) {
        double t0 = now_ms();
        cpu_compress(input, layout, ref_frames.data(), ref_meta);
        double t1 = now_ms();
        cpu_decompress(ref_frames.data(), ref_meta, layout, ref_output.data());
        double t2 = now_ms();
        cpu_ms = min(cpu_ms, t1 - t0);
        cpu_decomp_ms = min(cpu_decomp_ms, t2 - t1);
    }
    printf("\n%-14s %9s %9s %9s %10s %10s\n", "impl", "H2D", "kernel", "D2H", "end2end", "decomp");
    printf("%-14s %9s %9.3f %9s %10.3f %10.3f   (ms)\n", "cpu_serial", "-", cpu_ms, "-", cpu_ms, cpu_decomp_ms);
    if (csv) {
        fprintf(csv, "cpu_serial,%d,%d,%d,%d,0,%.4f,0,%.4f,%.4f,cpu,%.2f,%.2f\n", layout.rows, layout.cols,
                layout.frame_height, layout.frame_width, cpu_ms, cpu_ms, cpu_decomp_ms,
                min_bytes / cpu_ms / 1e6, min_bytes / cpu_decomp_ms / 1e6);
    }
    if (layout.cols % 4 != 0 || layout.frame_width % 4 != 0) {
        printf("\n[FAIL] GPU kernel needs cols %% 4 == 0 (got %d); pad the rows first\n", layout.cols);
        fail = 1;
    } else {
        GpuBuffers* gpu = gpu_alloc(layout);
        vector<double> h2d_ms, kernel_ms, d2h_ms, dec_ms;
        memset(frames, 0xAB, layout.frames_bytes());
        for (int it = -1; it < iters; it++) {
            gpu_timer_start();
            gpu_upload_input(gpu, input, layout);
            double h2d = gpu_timer_stop();

            gpu_timer_start();
            gpu_compress(gpu, layout);
            double kernel = gpu_timer_stop();

            double t0 = now_ms();
            gpu_download_frames(gpu, frames, gpu_meta, layout);
            double d2h = now_ms() - t0;

            gpu_timer_start();
            gpu_decompress(gpu, layout);
            double dec = gpu_timer_stop();

            if (it >= 0) {
                h2d_ms.push_back(h2d);
                kernel_ms.push_back(kernel);
                d2h_ms.push_back(d2h);
                dec_ms.push_back(dec);
            }
        }
        double h2d = median(h2d_ms), kernel = median(kernel_ms), d2h = median(d2h_ms), dec = median(dec_ms);
        double end_to_end_ms = h2d + kernel + d2h;
        printf("%-14s %9.3f %9.3f %9.3f %10.3f %10.3f\n", "gpu_rowblock", h2d, kernel, d2h, end_to_end_ms, dec);
        if (csv) {
            fprintf(csv, "gpu_rowblock,%d,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%s,%.2f,%.2f\n", layout.rows, layout.cols,
                    layout.frame_height, layout.frame_width, h2d, kernel, d2h, end_to_end_ms, dec, gpu_name.c_str(),
                    min_bytes / kernel / 1e6, min_bytes / dec / 1e6);
        }

        printf("\nGPU: %s, peak DRAM bandwidth %.0f GB/s, %d threads/block\n", gpu_name.c_str(), peak_gbps, GPU_BLOCK_SIZE);
        printf("compress:   %.3f ms, floor %.3f ms (%.1f MB min traffic), %.0f GB/s = %.0f%% of peak\n",
               kernel, min_bytes / peak_gbps / 1e6, min_bytes / 1e6, min_bytes / kernel / 1e6, 100 * min_bytes / kernel / 1e6 / peak_gbps);
        printf("decompress: %.3f ms, floor %.3f ms, %.0f GB/s = %.0f%% of peak\n", dec,
               min_bytes / peak_gbps / 1e6, min_bytes / dec / 1e6, 100 * min_bytes / dec / 1e6 / peak_gbps);
        printf("speedup vs cpu_serial: %.0fx (kernel), %.1fx (incl. transfers), %.0fx (decompress)\n",
               cpu_ms / kernel, cpu_ms / end_to_end_ms, cpu_decomp_ms / dec);

        printf("\ncorrectness:\n");
        size_t bad_bytes = 0, first_bad = (size_t)-1;
        for (size_t i = 0; i < layout.frames_bytes(); i++) {
            if (frames[i] != ref_frames[i]) {
                if (!bad_bytes) first_bad = i;
                bad_bytes++;
            }
        }
        size_t bad_meta_rows = 0;
        for (int row = 0; row < layout.rows; row++) {
            if (gpu_meta.min_weight[row] != ref_meta.min_weight[row] || gpu_meta.scale[row] != ref_meta.scale[row]) bad_meta_rows++;
        }
        if (bad_bytes || bad_meta_rows) {
            fail = 1;
            printf("  [FAIL] %-12s %zu/%zu frame bytes differ (first @%zu), %zu rows of metadata differ\n",
                   "gpu_rowblock", bad_bytes, layout.frames_bytes(), first_bad, bad_meta_rows);
        } else {
            printf("  [ OK ] %-12s frames + metadata bit-identical to CPU reference\n", "gpu_rowblock");
        }

        fill(output.begin(), output.end(), -1.f);
        gpu_upload_frames(gpu, ref_frames.data(), ref_meta, layout);
        gpu_decompress(gpu, layout);
        gpu_download_output(gpu, output.data(), layout);
        double max_diff = 0;
        for (size_t i = 0; i < num_weights; i++) {
            max_diff = max(max_diff, fabs((double)output[i] - ref_output[i]));
        }
        bool ok = max_diff <= 1e-6;
        if (!ok) fail = 1;
        printf("  [%s] %-12s decompress max |diff| vs CPU reference = %.3g\n", ok ? " OK " : "FAIL", "gpu_rowblock", max_diff);

        gpu_free(gpu);
    }

    size_t meta_bytes = layout.rows * 2 * sizeof(float) + 16;
    Err quant_error = error_stats(input, ref_output.data(), num_weights);
    printf("\nquantization-only baseline: ratio %.2fx, RMSE %.3g, max|err| %.3g, SNR %.1f dB\n",
           input_bytes / (num_weights + meta_bytes), quant_error.rmse, quant_error.maxabs, quant_error.snr_db);

    if (codec) {
        vector<uint8_t> decoded_frames(layout.frames_bytes());
        CodecResult codec_result = codec_roundtrip(ref_frames.data(), layout, qp, preset.c_str(), decoded_frames.data());
        if (!codec_result.ok) {
            printf("codec round trip FAILED\n");
            fail = 1;
        }
        else {
            cpu_decompress(decoded_frames.data(), ref_meta, layout, output.data());
            Err codec_error = error_stats(input, output.data(), num_weights);
            size_t total = codec_result.bitstream_bytes + meta_bytes;
            printf("H.265 (x265 %s, %s): bitstream %zu B, ratio %.2fx (%.3f bits/weight), RMSE %.3g, "
                   "max|err| %.3g, SNR %.1f dB\n",
                   preset.c_str(), qp < 0 ? "lossless" : ("qp=" + to_string(qp)).c_str(),
                   codec_result.bitstream_bytes, input_bytes / total, total * 8.0 / num_weights, codec_error.rmse, codec_error.maxabs, codec_error.snr_db);
            printf("codec time: encode %.1f ms, decode %.1f ms (ffmpeg CLI incl. process start)\n",
                   codec_result.encode_ms, codec_result.decode_ms);
            if (qp < 0 && memcmp(decoded_frames.data(), ref_frames.data(), decoded_frames.size()) != 0) {
                printf("[FAIL] lossless codec output differs from input frames\n");
                fail = 1;
            }
            if (csv) {
                fprintf(csv, "codec_qp%d,%d,%d,%d,%d,0,0,0,%.4f,%.4f,ratio=%.3f;snr=%.2f;rmse=%.4g,,\n",
                        qp, layout.rows, layout.cols, layout.frame_height, layout.frame_width, codec_result.encode_ms, codec_result.decode_ms,
                        input_bytes / total, codec_error.snr_db, codec_error.rmse);
            }
        }
    }
    if (csv) fclose(csv);
    printf("\n%s\n", fail ? "SOME CHECKS FAILED" : "all correctness checks passed");
    gpu_host_free(input);
    gpu_host_free(frames);
    return fail;
}
