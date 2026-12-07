#include "fable/kernels/kernels.cuh"
#include <cuda_runtime.h>
#include <cmath>

namespace fable::kernels {

namespace {

constexpr int kWarpSize = 32;

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float device_clamp(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}

// Поддерживает и классический RMSNorm (weight_offset = 0.0f), и Zero-Centered RMSNorm (weight_offset = 1.0f)
__global__ void rmsnorm_kernel_f32(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    std::size_t hidden_dim,
    float eps,
    float weight_offset
) {
    __shared__ float shared_warp_sums[32];

    const std::size_t row = blockIdx.x;
    const float* row_x = x + row * hidden_dim;
    float* row_out = out + row * hidden_dim;

    float thread_sum_sq = 0.0f;
    for (std::size_t i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        const float v = row_x[i];
        thread_sum_sq += v * v;
    }

    const int lane = threadIdx.x % kWarpSize;
    const int warp_id = threadIdx.x / kWarpSize;
    const int num_warps = blockDim.x / kWarpSize;

    thread_sum_sq = warp_reduce_sum(thread_sum_sq);
    if (lane == 0) {
        shared_warp_sums[warp_id] = thread_sum_sq;
    }
    __syncthreads();

    float total_sum_sq = (threadIdx.x < static_cast<unsigned>(num_warps)) ? shared_warp_sums[lane] : 0.0f;
    if (warp_id == 0) {
        total_sum_sq = warp_reduce_sum(total_sum_sq);
        if (lane == 0) {
            shared_warp_sums[0] = rsqrtf(total_sum_sq / static_cast<float>(hidden_dim) + eps);
        }
    }
    __syncthreads();

    const float inv_rms = shared_warp_sums[0];
    for (std::size_t i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        row_out[i] = (row_x[i] * inv_rms) * (weight_offset + weight[i]);
    }
}

__global__ void rope_inplace_kernel_f32(
    float* __restrict__ q_or_k,
    std::size_t num_heads,
    std::size_t head_dim,
    std::size_t token_pos,
    float rope_theta
) {
    const std::size_t half_dim = head_dim / 2;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total_pairs = num_heads * half_dim;
    if (idx >= total_pairs) return;

    const std::size_t h = idx / half_dim;
    const std::size_t i = idx % half_dim;

    const float freq = powf(rope_theta, -static_cast<float>(2 * i) / static_cast<float>(head_dim));
    const float angle = static_cast<float>(token_pos) * freq;
    float sin_a = 0.0f;
    float cos_a = 0.0f;
    __sincosf(angle, &sin_a, &cos_a);

    float* vec = q_or_k + h * head_dim;
    const float x0 = vec[i];
    const float x1 = vec[i + half_dim];
    vec[i]            = x0 * cos_a - x1 * sin_a;
    vec[i + half_dim] = x1 * cos_a + x0 * sin_a;
}

// Clipped Fused SwiGLU (OpenAI gpt-oss практика для MXFP4/NVFP4) с векторизацией float4
__global__ void clipped_swiglu_kernel_f32(
    float* __restrict__ out,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    std::size_t num_elements,
    float clip_limit
) {
    const float out_limit = clip_limit * clip_limit;
    const std::size_t idx4 = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (idx4 + 3 < num_elements) {
        const float4 g4 = *reinterpret_cast<const float4*>(gate + idx4);
        const float4 u4 = *reinterpret_cast<const float4*>(up + idx4);

        const float gx = device_clamp(g4.x, -clip_limit, clip_limit);
        const float gy = device_clamp(g4.y, -clip_limit, clip_limit);
        const float gz = device_clamp(g4.z, -clip_limit, clip_limit);
        const float gw = device_clamp(g4.w, -clip_limit, clip_limit);

        const float ux = device_clamp(u4.x, -clip_limit, clip_limit);
        const float uy = device_clamp(u4.y, -clip_limit, clip_limit);
        const float uz = device_clamp(u4.z, -clip_limit, clip_limit);
        const float uw = device_clamp(u4.w, -clip_limit, clip_limit);

        float4 r4;
        r4.x = device_clamp((gx / (1.0f + __expf(-gx))) * ux, -out_limit, out_limit);
        r4.y = device_clamp((gy / (1.0f + __expf(-gy))) * uy, -out_limit, out_limit);
        r4.z = device_clamp((gz / (1.0f + __expf(-gz))) * uz, -out_limit, out_limit);
        r4.w = device_clamp((gw / (1.0f + __expf(-gw))) * uw, -out_limit, out_limit);
        *reinterpret_cast<float4*>(out + idx4) = r4;
    } else {
        for (std::size_t i = idx4; i < num_elements; ++i) {
            const float g = device_clamp(gate[i], -clip_limit, clip_limit);
            const float u = device_clamp(up[i], -clip_limit, clip_limit);
            out[i] = device_clamp((g / (1.0f + __expf(-g))) * u, -out_limit, out_limit);
        }
    }
}

// Gated DeltaNet Recurrent Step на GPU (1 блок = 1 голова внимания, head_dim <= 256)
__global__ void gated_deltanet_step_kernel_f32(
    float* __restrict__ state_matrix,
    float* __restrict__ out,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ z_gate,
    const float* __restrict__ decay_alpha,
    const float* __restrict__ delta_beta,
    std::size_t head_dim
) {
    __shared__ float s_q[256];
    __shared__ float s_k[256];
    __shared__ float s_norms[2];

    const std::size_t h = blockIdx.x;
    const std::size_t tid = threadIdx.x;
    if (tid >= head_dim) return;

    float* S = state_matrix + h * head_dim * head_dim;
    const float q_val = q[h * head_dim + tid];
    const float k_val = k[h * head_dim + tid];

    // Быстрая редукция L2-нормы Q и K в shared memory
    if (tid == 0) {
        s_norms[0] = 1e-6f;
        s_norms[1] = 1e-6f;
    }
    __syncthreads();
    atomicAdd(&s_norms[0], q_val * q_val);
    atomicAdd(&s_norms[1], k_val * k_val);
    __syncthreads();

    s_q[tid] = q_val * rsqrtf(s_norms[0]);
    s_k[tid] = k_val * rsqrtf(s_norms[1]);
    __syncthreads();

    const float alpha = decay_alpha[h];
    const float beta  = delta_beta[h];

    // Каждый поток tid отвечает за строку i = tid матрицы состояния S[i, 0..head_dim-1]!
    float* s_row = S + tid * head_dim;
    float pred = 0.0f;
    for (std::size_t j = 0; j < head_dim; ++j) {
        pred += s_row[j] * s_k[j];
    }
    pred *= alpha;

    const float delta_err = beta * (v[h * head_dim + tid] - pred);
    float read_acc = 0.0f;
    for (std::size_t j = 0; j < head_dim; ++j) {
        const float s_new = alpha * s_row[j] + delta_err * s_k[j];
        s_row[j] = s_new;
        read_acc += s_new * s_q[j];
    }

    const float zg = z_gate[h * head_dim + tid];
    out[h * head_dim + tid] = read_acc * (zg / (1.0f + __expf(-zg)));
}

// Таблица OCP MXFP4 (E2M1) в константной памяти GPU Blackwell (RTX 5050 sm_120)
__constant__ float kDeviceE2M1Lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// 1 варп = 1 выходная строка r, 32 потока параллельно деквантуют блоки MXFP4 по 32 элемента!
__global__ void gemv_mxfp4_subspace_kernel_f32(
    float* __restrict__ out,
    const std::uint8_t* __restrict__ weight_mxfp4,
    const float* __restrict__ x,
    std::size_t out_rows,
    std::size_t full_cols,
    std::size_t active_cols
) {
    const std::size_t warp_global = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / kWarpSize;
    const int lane = threadIdx.x % kWarpSize;
    if (warp_global >= out_rows) return;

    const std::size_t cols = active_cols < full_cols ? active_cols : full_cols;
    const std::size_t full_blocks = (full_cols + 31ULL) / 32ULL;
    const std::size_t active_blocks = (cols + 31ULL) / 32ULL;
    const std::uint8_t* row_ptr = weight_mxfp4 + warp_global * full_blocks * 17ULL;

    float sum = 0.0f;
    for (std::size_t b = static_cast<std::size_t>(lane); b < active_blocks; b += kWarpSize) {
        const std::uint8_t* blk = row_ptr + b * 17ULL;
        const std::uint8_t exp_b = blk[0];
        if (exp_b == 0U) continue;
        const float scale = __uint_as_float(static_cast<unsigned int>(exp_b) << 23U);
        const std::size_t base = b * 32ULL;

        float blk_acc = 0.0f;
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            const std::size_t c0 = base + static_cast<std::size_t>(p * 2);
            if (c0 < cols) {
                const std::uint8_t byte_val = blk[1 + p];
                blk_acc += kDeviceE2M1Lut[byte_val & 0x0FU] * x[c0];
                if (c0 + 1ULL < cols) {
                    blk_acc += kDeviceE2M1Lut[(byte_val >> 4U) & 0x0FU] * x[c0 + 1ULL];
                }
            }
        }
        sum += scale * blk_acc;
    }

    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        out[warp_global] = sum;
    }
}

} // namespace

void rmsnorm_cuda_f32(
    float* d_out,
    const float* d_x,
    const float* d_weight,
    std::size_t rows,
    std::size_t hidden_dim,
    float eps,
    bool zero_centered,
    void* cuda_stream
) {
    const int threads = 256;
    auto stream = static_cast<cudaStream_t>(cuda_stream);
    rmsnorm_kernel_f32<<<static_cast<unsigned>(rows), threads, 0, stream>>>(
        d_out, d_x, d_weight, hidden_dim, eps, zero_centered ? 1.0f : 0.0f
    );
}

void rope_inplace_cuda_f32(
    float* d_q_or_k,
    std::size_t num_heads,
    std::size_t head_dim,
    std::size_t token_pos,
    float rope_theta,
    void* cuda_stream
) {
    const std::size_t total_pairs = num_heads * (head_dim / 2);
    const unsigned threads = 256;
    const unsigned blocks = static_cast<unsigned>((total_pairs + threads - 1) / threads);
    auto stream = static_cast<cudaStream_t>(cuda_stream);
    rope_inplace_kernel_f32<<<blocks, threads, 0, stream>>>(
        d_q_or_k, num_heads, head_dim, token_pos, rope_theta
    );
}

void clipped_swiglu_cuda_f32(
    float* d_out,
    const float* d_gate,
    const float* d_up,
    std::size_t num_elements,
    float clip_limit,
    void* cuda_stream
) {
    const std::size_t vec_elems = (num_elements + 3) / 4;
    const unsigned threads = 256;
    const unsigned blocks = static_cast<unsigned>((vec_elems + threads - 1) / threads);
    auto stream = static_cast<cudaStream_t>(cuda_stream);
    clipped_swiglu_kernel_f32<<<blocks, threads, 0, stream>>>(
        d_out, d_gate, d_up, num_elements, clip_limit
    );
}

void gated_deltanet_step_cuda_f32(
    float* d_state_matrix,
    float* d_out,
    const float* d_q,
    const float* d_k,
    const float* d_v,
    const float* d_z_gate,
    const float* d_decay_alpha,
    const float* d_delta_beta,
    std::size_t num_heads,
    std::size_t head_dim,
    void* cuda_stream
) {
    auto stream = static_cast<cudaStream_t>(cuda_stream);
    gated_deltanet_step_kernel_f32<<<static_cast<unsigned>(num_heads), static_cast<unsigned>(head_dim), 0, stream>>>(
        d_state_matrix, d_out, d_q, d_k, d_v, d_z_gate, d_decay_alpha, d_delta_beta, head_dim
    );
}

void gemv_mxfp4_subspace_cuda_f32(
    float* d_out,
    const std::uint8_t* d_weight_mxfp4,
    const float* d_x,
    std::size_t out_rows,
    std::size_t full_cols,
    std::size_t active_cols,
    void* cuda_stream
) {
    const unsigned threads = 256; // 8 варпов на блок = 8 строк параллельно
    const unsigned warps_per_block = threads / kWarpSize;
    const unsigned blocks = static_cast<unsigned>((out_rows + warps_per_block - 1) / warps_per_block);
    auto stream = static_cast<cudaStream_t>(cuda_stream);
    gemv_mxfp4_subspace_kernel_f32<<<blocks, threads, 0, stream>>>(
        d_out, d_weight_mxfp4, d_x, out_rows, full_cols, active_cols
    );
}

} // namespace fable::kernels
