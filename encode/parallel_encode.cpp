#include "compress.h"
#include "gpu_helper.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>
#include <cuda_runtime.h>
#include <unistd.h>

using namespace std;

static double now_ms() {
    using namespace chrono;
    return duration<double, milli>(steady_clock::now().time_since_epoch()).count();
}

struct Chunk {
    int first_frame, num_frames;
};

struct EncodeSettings {
    int frame_height, frame_width;
    size_t frame_pixels;
    string preset, x265_params, work_dir;
};

struct StreamCheck {
    size_t bitstream_bytes = 0, mismatched_pixels = 0;
    int max_pixel_error = 0;
    bool decoded_ok = false;
};

struct RunResult {
    double wall_ms = 0;
    bool encoded_ok = false, frames_match = true;
    StreamCheck check;
};

static string chunk_path(const EncodeSettings& settings, int chunk_index) {
    return settings.work_dir + "/chunk_" + to_string(chunk_index) + ".hevc";
}

struct PipeDeleter {
    void operator()(FILE* p) const { if (p) pclose(p); }
};
using UniquePipe = unique_ptr<FILE, PipeDeleter>;

static bool encode_chunk(const uint8_t* frames, const Chunk& chunk, const EncodeSettings& settings, const string& output_path) {
    string command = "ffmpeg -loglevel error -y -f rawvideo -pix_fmt gray -s " + to_string(settings.frame_width) + "x" +
                     to_string(settings.frame_height) + " -i - -c:v libx265 -preset " + settings.preset + " -x265-params " +
                     settings.x265_params + " -f hevc '" + output_path + "'";
                     
    UniquePipe pipe(popen(command.c_str(), "w"));
    if (!pipe) {
        fprintf(stderr, "Error: Failed to launch ffmpeg for chunk %d\n", chunk.first_frame);
        return false;
    }
    
    size_t chunk_bytes = chunk.num_frames * settings.frame_pixels;
    size_t written = fwrite(frames + chunk.first_frame * settings.frame_pixels, 1, chunk_bytes, pipe.get());
    
    if (written != chunk_bytes) {
        fprintf(stderr, "Error: Failed to write all frames for chunk %d\n", chunk.first_frame);
        return false;
    }
    
    return true;
}

class EncoderPool {
public:
    EncoderPool(const uint8_t* frames, const vector<Chunk>& chunks, const EncodeSettings& settings, int num_workers)
        : frames(frames), chunks(chunks), settings(settings) {
        for (int worker = 0; worker < num_workers; worker++) {
            workers.emplace_back([this] { worker_loop(); });
        }
    }

    void mark_ready(int chunk_index) {
        {
            lock_guard<mutex> lock(queue_mutex);
            ready_chunks.push_back(chunk_index);
        }
        queue_changed.notify_one();
    }

    bool finish() {
        {
            lock_guard<mutex> lock(queue_mutex);
            closed = true;
        }
        queue_changed.notify_all();
        for (thread& worker : workers) {
            worker.join();
        }
        return !failed;
    }

private:
    void worker_loop() {
        while (true) {
            int chunk_index;
            {
                unique_lock<mutex> lock(queue_mutex);
                queue_changed.wait(lock, [this] { return !ready_chunks.empty() || closed; });
                if (ready_chunks.empty()) {
                    return;
                }
                chunk_index = ready_chunks.front();
                ready_chunks.pop_front();
            }
            if (!encode_chunk(frames, chunks[chunk_index], settings, chunk_path(settings, chunk_index))) {
                failed = true;
            }
        }
    }

    const uint8_t* frames;
    const vector<Chunk>& chunks;
    const EncodeSettings& settings;
    vector<thread> workers;
    mutex queue_mutex;
    condition_variable queue_changed;
    deque<int> ready_chunks;
    bool closed = false;
    atomic<bool> failed{false};
};

static StreamCheck check_stream(const uint8_t* frames, size_t frames_bytes, int num_chunks, const EncodeSettings& settings) {
    StreamCheck check;
    string stream_path = settings.work_dir + "/all.hevc";
    string decoded_path = settings.work_dir + "/decoded.y";
    
    {
        ofstream stream(stream_path, ios::binary);
        if (!stream) {
            fprintf(stderr, "Error: Could not open output stream %s\n", stream_path.c_str());
            return check;
        }

        for (int chunk_index = 0; chunk_index < num_chunks; chunk_index++) {
            ifstream chunk_file(chunk_path(settings, chunk_index), ios::binary | ios::ate);
            if (!chunk_file) {
                fprintf(stderr, "Error: Could not read chunk %d\n", chunk_index);
                return check;
            }
            
            streamsize size = chunk_file.tellg();
            chunk_file.seekg(0, ios::beg);
            
            vector<char> buffer(size);
            if (chunk_file.read(buffer.data(), size)) {
                stream.write(buffer.data(), size);
                check.bitstream_bytes += size;
            }
        }
    }

    string command = "ffmpeg -loglevel error -y -f hevc -i '" + stream_path + "' -f rawvideo -pix_fmt gray '" + decoded_path + "'";
    if (int ret = system(command.c_str()); ret != 0) {
        fprintf(stderr, "Error: FFmpeg decode failed with exit code %d. Command: %s\n", ret, command.c_str());
        return check;
    }
    
    vector<uint8_t> decoded(frames_bytes);
    {
        ifstream decoded_file(decoded_path, ios::binary);
        if (!decoded_file) {
            fprintf(stderr, "Error: Could not open decoded output %s\n", decoded_path.c_str());
            return check;
        }
        decoded_file.read(reinterpret_cast<char*>(decoded.data()), frames_bytes);
        check.decoded_ok = (decoded_file.gcount() == (streamsize)frames_bytes);
        if (!check.decoded_ok) {
            fprintf(stderr, "Error: Size mismatch on decode. Expected %zu, got %zu\n", frames_bytes, (size_t)decoded_file.gcount());
        }
    }

    for (size_t i = 0; i < frames_bytes; i++) {
        int pixel_error = abs(decoded[i] - frames[i]);
        if (pixel_error > 0) {
            check.mismatched_pixels++;
            check.max_pixel_error = max(check.max_pixel_error, pixel_error);
        }
    }
    return check;
}

static RunResult run_encode_only(const uint8_t* frames, size_t frames_bytes, const vector<Chunk>& chunks,
                                 const EncodeSettings& settings, int num_workers) {
    RunResult result;
    double start = now_ms();
    EncoderPool pool(frames, chunks, settings, num_workers);
    for (int chunk_index = 0; chunk_index < (int)chunks.size(); chunk_index++) {
        pool.mark_ready(chunk_index);
    }
    result.encoded_ok = pool.finish();
    result.wall_ms = now_ms() - start;
    result.check = check_stream(frames, frames_bytes, chunks.size(), settings);
    return result;
}

static RunResult run_end_to_end(GpuBuffers* gpu, const float* input, uint8_t* frames, const uint8_t* reference_frames,
                                const Layout& layout, const vector<Chunk>& tile_row_chunks, const EncodeSettings& settings,
                                int num_workers, bool pipelined) {
    RunResult result;
    memset(frames, 0, layout.frames_bytes());
    size_t tile_row_bytes = layout.tile_cols * layout.frame_pixels();
    double start = now_ms();
    EncoderPool pool(frames, tile_row_chunks, settings, num_workers);
    gpu_upload_input(gpu, input, layout);
    
    if (pipelined) {
        for (int tile_row = 0; tile_row < layout.tile_rows; tile_row++) {
            int first_row = tile_row * layout.frame_height;
            Layout tile_row_layout(min(layout.frame_height, layout.rows - first_row), layout.cols, layout.frame_height, layout.frame_width);
            GpuBuffers tile_row_buffers = *gpu;
            tile_row_buffers.input += first_row * layout.cols;
            tile_row_buffers.min_weight += first_row;
            tile_row_buffers.scale += first_row;
            tile_row_buffers.frames += tile_row * tile_row_bytes;
            
            gpu_compress(&tile_row_buffers, tile_row_layout);
            cudaMemcpy(frames + tile_row * tile_row_bytes, tile_row_buffers.frames, tile_row_bytes, cudaMemcpyDeviceToHost);
            pool.mark_ready(tile_row);
        }
    } else {
        gpu_compress(gpu, layout);
        cudaMemcpy(frames, gpu->frames, layout.frames_bytes(), cudaMemcpyDeviceToHost);
        for (int tile_row = 0; tile_row < layout.tile_rows; tile_row++) {
            pool.mark_ready(tile_row);
        }
    }
    
    result.encoded_ok = pool.finish();
    result.wall_ms = now_ms() - start;
    result.frames_match = memcmp(frames, reference_frames, layout.frames_bytes()) == 0;
    result.check = check_stream(frames, layout.frames_bytes(), tile_row_chunks.size(), settings);
    return result;
}

static void print_row(const char* name, int num_chunks, int num_workers, const char* x265_threads, const RunResult& result,
                      double baseline_ms, double input_bytes, size_t meta_bytes) {
    double ratio = input_bytes / (result.check.bitstream_bytes + meta_bytes);
    bool ok = result.encoded_ok && result.frames_match && result.check.decoded_ok;
    printf("%-28s %6d %7d %8s %10.1f %8.2fx %12zu %7.3f  %s (pixels off %zu, max %d)\n", name, num_chunks, num_workers,
           x265_threads, result.wall_ms, baseline_ms / result.wall_ms, result.check.bitstream_bytes, ratio, ok ? "OK" : "FAIL",
           result.check.mismatched_pixels, result.check.max_pixel_error);
}

int main(int argc, char** argv) {
    int rows = 4096, cols = 4096, qp = 4;
    string preset = "fast", workers_list;
    
    for (int i = 1; i < argc; i++) {
        string key = argv[i];
        if (i + 1 >= argc) {
            fprintf(stderr, "Error: Missing value for argument %s\n", key.c_str());
            return 1;
        }
        string value = argv[++i];

        try {
            if (key == "--rows") rows = stoi(value);
            else if (key == "--cols") cols = stoi(value);
            else if (key == "--qp") qp = stoi(value);
            else if (key == "--preset") preset = value;
            else if (key == "--workers") workers_list = value;
            else {
                fprintf(stderr, "Error: Unknown argument %s\n", key.c_str());
                return 1;
            }
        } catch (const invalid_argument& e) {
            fprintf(stderr, "Error: Invalid number format for %s\n", key.c_str());
            return 1;
        }
    }

    int num_cores = thread::hardware_concurrency();
    vector<int> worker_counts;
    if (workers_list.empty()) {
        for (int workers = 1; workers < num_cores; workers *= 2) {
            worker_counts.push_back(workers);
        }
        worker_counts.push_back(num_cores);
    } else {
        for (size_t start = 0; start < workers_list.size();) {
            size_t comma = workers_list.find(',', start);
            if (comma == string::npos) comma = workers_list.size();
            worker_counts.push_back(stoi(workers_list.substr(start, comma - start)));
            start = comma + 1;
        }
    }
    int max_workers = worker_counts.back();

    Layout layout(rows, cols, 512, 512);
    float* input;
    uint8_t* frames;
    cudaMallocHost(&input, layout.num_elements() * sizeof(float));
    cudaMallocHost(&frames, layout.frames_bytes());
    
    mt19937 rng(618);
    normal_distribution<float> normal(0.f, 0.02f);
    for (size_t i = 0; i < layout.num_elements(); i++) {
        input[i] = normal(rng);
    }

    GpuBuffers* gpu = gpu_alloc(layout);
    gpu_upload_input(gpu, input, layout);
    gpu_compress(gpu, layout);
    
    vector<uint8_t> reference_frames(layout.frames_bytes());
    cudaMemcpy(reference_frames.data(), gpu->frames, layout.frames_bytes(), cudaMemcpyDeviceToHost);

    EncodeSettings settings;
    settings.frame_height = layout.frame_height;
    settings.frame_width = layout.frame_width;
    settings.frame_pixels = layout.frame_pixels();
    settings.preset = preset;
    settings.work_dir = "/tmp/tcomp_encode_" + to_string(getpid());
    filesystem::create_directories(settings.work_dir);
    
    string quality = qp < 0 ? "lossless=1" : "qp=" + to_string(qp);
    string single_thread_params = quality + ":log-level=error:pools=1:frame-threads=1";
    string all_cores_params = quality + ":log-level=error";

    vector<Chunk> whole_stream = {{0, (int)layout.num_frames()}};
    vector<Chunk> tile_row_chunks;
    for (int tile_row = 0; tile_row < layout.tile_rows; tile_row++) {
        tile_row_chunks.push_back({tile_row * layout.tile_cols, layout.tile_cols});
    }
    
    double input_bytes = layout.num_elements() * sizeof(float);
    size_t meta_bytes = 2 * layout.rows * sizeof(float);

    printf("matrix %dx%d fp32 -> %zu frames of 512x512 (%d chunks of %d frames), x265 preset %s, %s, %d cores\n", rows, cols,
           layout.num_frames(), layout.tile_rows, layout.tile_cols, preset.c_str(), quality.c_str(), num_cores);
    printf("%-28s %6s %7s %8s %10s %9s %12s %7s  %s\n", "config", "chunks", "workers", "x265 thr", "wall ms", "speedup",
           "bitstream B", "ratio", "check");

    settings.x265_params = single_thread_params;
    RunResult serial = run_encode_only(reference_frames.data(), layout.frames_bytes(), whole_stream, settings, 1);
    double baseline_ms = serial.wall_ms;
    print_row("one stream, serial", 1, 1, "1", serial, baseline_ms, input_bytes, meta_bytes);

    settings.x265_params = all_cores_params;
    RunResult x265_threads = run_encode_only(reference_frames.data(), layout.frames_bytes(), whole_stream, settings, 1);
    print_row("one stream, x265 threads", 1, 1, "all", x265_threads, baseline_ms, input_bytes, meta_bytes);

    settings.x265_params = single_thread_params;
    for (int num_workers : worker_counts) {
        RunResult chunked = run_encode_only(reference_frames.data(), layout.frames_bytes(), tile_row_chunks, settings, num_workers);
        print_row("chunks in parallel", tile_row_chunks.size(), num_workers, "1", chunked, baseline_ms, input_bytes, meta_bytes);
    }

    RunResult gpu_then_encode = run_end_to_end(gpu, input, frames, reference_frames.data(), layout, tile_row_chunks, settings, max_workers, false);
    print_row("GPU all, then encode", tile_row_chunks.size(), max_workers, "1", gpu_then_encode, baseline_ms, input_bytes, meta_bytes);
    
    RunResult pipelined = run_end_to_end(gpu, input, frames, reference_frames.data(), layout, tile_row_chunks, settings, max_workers, true);
    print_row("GPU per chunk, pipelined", tile_row_chunks.size(), max_workers, "1", pipelined, baseline_ms, input_bytes, meta_bytes);

    filesystem::remove_all(settings.work_dir);
    gpu_free(gpu);
    cudaFreeHost(input);
    cudaFreeHost(frames);
    
    return 0;
}