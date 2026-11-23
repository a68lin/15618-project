#include "compress.h"
#include <algorithm>
#include <cmath>
#include <cstring>

using namespace std;

void cpu_compress(const float* input, const Layout& layout, uint8_t* frames, RowMeta& meta) {
    const int num_rows = layout.rows, num_cols = layout.cols;
    meta.min_weight.assign(num_rows, 0.f);
    meta.scale.assign(num_rows, 0.f);
    vector<float> inverse_scales(num_rows);
    vector<uint8_t> quantized(layout.num_elements());
    for (int row = 0; row < num_rows; row++) {
        const float* row_values = input + row * num_cols;
        float min_weight = row_values[0], max_weight = row_values[0];
        for (int col = 1; col < num_cols; col++) {
            min_weight = min(min_weight, row_values[col]);
            max_weight = max(max_weight, row_values[col]);
        }
        float range = max_weight - min_weight;
        meta.min_weight[row] = min_weight;
        inverse_scales[row] = range > 0.f ? 255.0f / range : 0.f;
        meta.scale[row] = range / 255.0f;
    }
    for (int row = 0; row < num_rows; row++) {
        const float* row_values = input + row * num_cols;
        uint8_t* quantized_row = quantized.data() + row * num_cols;
        float min_weight = meta.min_weight[row], row_inverse_scale = inverse_scales[row];
        for (int col = 0; col < num_cols; col++) {
            float scaled = (row_values[col] - min_weight) * row_inverse_scale;
            quantized_row[col] = (uint8_t)(int)nearbyint(scaled);
        }
    }
    memset(frames, 0, layout.frames_bytes());
    for (int row = 0; row < num_rows; row++) {
        for (int col = 0; col < num_cols; col++) {
            frames[layout.frame_offset(row, col)] = quantized[row * num_cols + col];
        }
    }
}

void cpu_decompress(const uint8_t* frames, const RowMeta& meta, const Layout& layout, float* output) {
    for (int row = 0; row < layout.rows; row++) {
        float min_weight = meta.min_weight[row], scale = meta.scale[row];
        for (int col = 0; col < layout.cols; col++) {
            output[row * layout.cols + col] = (float)frames[layout.frame_offset(row, col)] * scale + min_weight;
        }
    }
}
