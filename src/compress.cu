#include "compress.h"
#include <cmath>
#include <cuda_runtime.h>

using namespace std;

constexpr int GPU_MAX_VEC4_PER_THREAD = 16;

__device__ __forceinline__ unsigned quantize_value(float weight, float min_weight, float inverse_scale) {
    int quantized = __float2int_rn(__fmul_rn(__fsub_rn(weight, min_weight), inverse_scale));
    return (unsigned)quantized;
}

__device__ __forceinline__ unsigned quantize_pack4(float4 chunk, float min_weight, float inverse_scale) {
    return quantize_value(chunk.x, min_weight, inverse_scale) |
        (quantize_value(chunk.y, min_weight, inverse_scale) << 8) |
        (quantize_value(chunk.z, min_weight, inverse_scale) << 16) |
        (quantize_value(chunk.w, min_weight, inverse_scale) << 24);
}

__device__ __forceinline__ void update_min_max4(float4 chunk, float& row_min, float& row_max) {
    row_min = fminf(row_min, fminf(fminf(chunk.x, chunk.y), fminf(chunk.z, chunk.w)));
    row_max = fmaxf(row_max, fmaxf(fmaxf(chunk.x, chunk.y), fmaxf(chunk.z, chunk.w)));
}

template <int VEC4_PER_THREAD>
__global__ void rowblock_compress_kernel(const float* input, Layout layout, float* min_weight_out, float* scale_out, uint8_t* frames) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int padded_vec4 = layout.padded_cols() >> 2;
    if (row >= layout.rows) {
        for (int i = tid; i < padded_vec4; i += GPU_BLOCK_SIZE) {
            *(unsigned*)(frames + layout.frame_offset(row, 4 * i)) = 0u;
        }
        return;
    }
    const float4* row_vec4 = (const float4*)(input + row * layout.cols);
    const int num_vec4 = layout.cols >> 2;
    float4 chunk[VEC4_PER_THREAD];
#pragma unroll
    for (int k = 0; k < VEC4_PER_THREAD; k++) {
        int i = tid + GPU_BLOCK_SIZE * k;
        if (i < num_vec4) chunk[k] = row_vec4[i];
    }
    float row_min = INFINITY, row_max = -INFINITY;
#pragma unroll
    for (int k = 0; k < VEC4_PER_THREAD; k++) {
        if (tid + GPU_BLOCK_SIZE * k < num_vec4) update_min_max4(chunk[k], row_min, row_max);
    }
    for (int i = GPU_BLOCK_SIZE * VEC4_PER_THREAD + tid; i < num_vec4; i += GPU_BLOCK_SIZE) {
        update_min_max4(row_vec4[i], row_min, row_max);
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        row_min = fminf(row_min, __shfl_xor_sync(0xffffffffu, row_min, offset));
        row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, offset));
    }
    __shared__ float shared_min[GPU_BLOCK_SIZE / 32], shared_max[GPU_BLOCK_SIZE / 32];
    if ((tid & 31) == 0) {
        shared_min[tid >> 5] = row_min;
        shared_max[tid >> 5] = row_max;
    }
    __syncthreads();
    row_min = shared_min[0];
    row_max = shared_max[0];
#pragma unroll
    for (int warp = 1; warp < GPU_BLOCK_SIZE / 32; warp++) {
        row_min = fminf(row_min, shared_min[warp]);
        row_max = fmaxf(row_max, shared_max[warp]);
    }

    float range = row_max - row_min;
    float inverse_scale = range > 0.f ? __fdiv_rn(255.0f, range) : 0.f;
    float scale = __fdiv_rn(range, 255.0f);
    if (tid == 0) {
        min_weight_out[row] = row_min;
        scale_out[row] = scale;
    }
#pragma unroll
    for (int k = 0; k < VEC4_PER_THREAD; k++) {
        int i = tid + GPU_BLOCK_SIZE * k;
        if (i < num_vec4) {
            *(unsigned*)(frames + layout.frame_offset(row, 4 * i)) = quantize_pack4(chunk[k], row_min, inverse_scale);
        }
    }
    for (int i = GPU_BLOCK_SIZE * VEC4_PER_THREAD + tid; i < num_vec4; i += GPU_BLOCK_SIZE) {
        *(unsigned*)(frames + layout.frame_offset(row, 4 * i)) = quantize_pack4(row_vec4[i], row_min, inverse_scale);
    }
    for (int i = num_vec4 + tid; i < padded_vec4; i += GPU_BLOCK_SIZE) {
        *(unsigned*)(frames + layout.frame_offset(row, 4 * i)) = 0u;
    }
}

__global__ void unpack_dequantize_kernel(const uint8_t* frames, Layout layout, const float* min_weights,
                                         const float* scales, float* output) {
    int col = 4 * (blockIdx.x * blockDim.x + threadIdx.x);
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= layout.rows || col >= layout.cols) return;
    float min_weight = min_weights[row], scale = scales[row];
    uchar4 packed = *(const uchar4*)(frames + layout.frame_offset(row, col));
    *(float4*)(output + row * layout.cols + col) =
        make_float4(packed.x * scale + min_weight,
                    packed.y * scale + min_weight,
                    packed.z * scale + min_weight,
                    packed.w * scale + min_weight);
}

void gpu_compress(GpuBuffers* gpu, const Layout& layout) {
    int vec4_per_thread = 1;
    while (vec4_per_thread < GPU_MAX_VEC4_PER_THREAD && vec4_per_thread * GPU_BLOCK_SIZE < layout.cols / 4) {
        vec4_per_thread *= 2;
    }
    int grid = layout.padded_rows();
    switch (vec4_per_thread) {
        case 1:
            rowblock_compress_kernel<1><<<grid, GPU_BLOCK_SIZE>>>(gpu->input, layout, gpu->min_weight, gpu->scale, gpu->frames);
            break;
        case 2:
            rowblock_compress_kernel<2><<<grid, GPU_BLOCK_SIZE>>>(gpu->input, layout, gpu->min_weight, gpu->scale, gpu->frames);
            break;
        case 4:
            rowblock_compress_kernel<4><<<grid, GPU_BLOCK_SIZE>>>(gpu->input, layout, gpu->min_weight, gpu->scale, gpu->frames);
            break;
        case 8:
            rowblock_compress_kernel<8><<<grid, GPU_BLOCK_SIZE>>>(gpu->input, layout, gpu->min_weight, gpu->scale, gpu->frames);
            break;
        default:
            rowblock_compress_kernel<16><<<grid, GPU_BLOCK_SIZE>>>(gpu->input, layout, gpu->min_weight, gpu->scale, gpu->frames);
            break;
    }
}

void gpu_decompress(GpuBuffers* gpu, const Layout& layout) {
    dim3 block(64, 4), grid((layout.cols / 4 + 63) / 64, (layout.rows + 3) / 4);
    unpack_dequantize_kernel<<<grid, block>>>(gpu->frames, layout, gpu->min_weight, gpu->scale, gpu->output);
}
