#pragma once
#include <cstdint>
#include <vector>

using namespace std;

#ifdef __CUDACC__
#define HOST_DEVICE __host__ __device__
#else
#define HOST_DEVICE
#endif

struct Layout {
    int rows, cols;
    int frame_height, frame_width;
    int tile_rows, tile_cols;
    Layout(int num_rows, int num_cols, int height, int width) : rows(num_rows), cols(num_cols), frame_height(height), frame_width(width) {
        tile_rows = (rows + frame_height - 1) / frame_height;
        tile_cols = (cols + frame_width - 1) / frame_width;
    }
    HOST_DEVICE size_t num_frames() const { return tile_rows * tile_cols; }
    HOST_DEVICE size_t frame_pixels() const { return frame_height * frame_width; }
    HOST_DEVICE size_t frames_bytes() const { return num_frames() * frame_pixels(); }
    HOST_DEVICE size_t num_elements() const { return rows * cols; }
    HOST_DEVICE int padded_rows() const { return tile_rows * frame_height; }
    HOST_DEVICE int padded_cols() const { return tile_cols * frame_width; }
    HOST_DEVICE size_t frame_offset(int row, int col) const {
        size_t frame = (row / frame_height) * tile_cols + (col / frame_width);
        return frame * frame_pixels() + (row % frame_height) * frame_width + (col % frame_width);
    }
};

struct RowMeta {
    vector<float> min_weight, scale;
};
