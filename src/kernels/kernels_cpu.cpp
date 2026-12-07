#include "fable/kernels/kernels.cuh"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <vector>

namespace fable::kernels {

namespace {

[[nodiscard]] inline float clamp_val(float x, float lo, float hi) noexcept {
    return x < lo ? lo : (x > hi ? hi : x);
}

void rmsnorm_impl(
    float* out,
    const float* x,
    const float* weight,
    std::size_t rows,
    std::size_t hidden_dim,
    float eps,
    float weight_offset
) noexcept {
    for (std::size_t r = 0; r < rows; ++r) {
        const float* row_x = x + r * hidden_dim;
        float* row_out = out + r * hidden_dim;

        double sum_sq = 0.0;
        for (std::size_t i = 0; i < hidden_dim; ++i) {
            sum_sq += static_cast<double>(row_x[i]) * static_cast<double>(row_x[i]);
        }
        const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(hidden_dim)) + eps);

        for (std::size_t i = 0; i < hidden_dim; ++i) {
            row_out[i] = (row_x[i] * inv_rms) * (weight_offset + weight[i]);
        }
    }
}

} // namespace

void rmsnorm_cpu_f32(
    float* out,
    const float* x,
    const float* weight,
    std::size_t rows,
    std::size_t hidden_dim,
    float eps
) noexcept {
    rmsnorm_impl(out, x, weight, rows, hidden_dim, eps, 0.0f);
}

void rmsnorm_zero_centered_cpu_f32(
    float* out,
    const float* x,
    const float* weight,
    std::size_t rows,
    std::size_t hidden_dim,
    float eps
) noexcept {
    rmsnorm_impl(out, x, weight, rows, hidden_dim, eps, 1.0f);
}

void rope_inplace_cpu_f32(
    float* q_or_k,
    std::size_t num_heads,
    std::size_t head_dim,
    std::size_t token_pos,
    float rope_theta
) noexcept {
    const std::size_t half_dim = head_dim / 2;
    for (std::size_t h = 0; h < num_heads; ++h) {
        float* vec = q_or_k + h * head_dim;
        for (std::size_t i = 0; i < half_dim; ++i) {
            const float freq = 1.0f / std::pow(rope_theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
            const float angle = static_cast<float>(token_pos) * freq;
            const float cos_a = std::cos(angle);
            const float sin_a = std::sin(angle);

            const float x0 = vec[i];
            const float x1 = vec[i + half_dim];
            vec[i]            = x0 * cos_a - x1 * sin_a;
            vec[i + half_dim] = x1 * cos_a + x0 * sin_a;
        }
    }
}

void fused_swiglu_cpu_f32(
    float* out,
    const float* gate,
    const float* up,
    std::size_t num_elements
) noexcept {
    for (std::size_t i = 0; i < num_elements; ++i) {
        const float g = gate[i];
        const float silu_g = g / (1.0f + std::exp(-g));
        out[i] = silu_g * up[i];
    }
}

void clipped_swiglu_cpu_f32(
    float* out,
    const float* gate,
    const float* up,
    std::size_t num_elements,
    float clip_limit
) noexcept {
    for (std::size_t i = 0; i < num_elements; ++i) {
        const float g = clamp_val(gate[i], -clip_limit, clip_limit);
        const float u = clamp_val(up[i], -clip_limit, clip_limit);
        const float silu_g = g / (1.0f + std::exp(-g));
        out[i] = clamp_val(silu_g * u, -clip_limit * clip_limit, clip_limit * clip_limit);
    }
}

void gated_deltanet_step_cpu_f32(
    float* state_matrix,
    float* out,
    const float* q,
    const float* k,
    const float* v,
    const float* z_gate,
    const float* decay_alpha,
    const float* delta_beta,
    std::size_t num_heads,
    std::size_t head_dim
) noexcept {
    std::vector<float> q_norm(head_dim);
    std::vector<float> k_norm(head_dim);
    std::vector<float> pred_v(head_dim);

    for (std::size_t h = 0; h < num_heads; ++h) {
        float* S = state_matrix + h * head_dim * head_dim;
        const float* q_h = q + h * head_dim;
        const float* k_h = k + h * head_dim;
        const float* v_h = v + h * head_dim;
        const float* z_h = z_gate + h * head_dim;
        float* out_h = out + h * head_dim;

        // 1. Внутриядерная L2-нормировка Q и K (ключевая стабилизация Qwen3.5!)
        float q_sq = 1e-6f;
        float k_sq = 1e-6f;
        for (std::size_t j = 0; j < head_dim; ++j) {
            q_sq += q_h[j] * q_h[j];
            k_sq += k_h[j] * k_h[j];
        }
        const float inv_q = 1.0f / std::sqrt(q_sq);
        const float inv_k = 1.0f / std::sqrt(k_sq);
        for (std::size_t j = 0; j < head_dim; ++j) {
            q_norm[j] = q_h[j] * inv_q;
            k_norm[j] = k_h[j] * inv_k;
        }

        const float alpha = decay_alpha[h];
        const float beta  = delta_beta[h];

        // 2. Вспоминаем текущее предсказание памяти: pred_v[i] = alpha * sum_j(S[i, j] * k_norm[j])
        for (std::size_t i = 0; i < head_dim; ++i) {
            float acc = 0.0f;
            const float* s_row = S + i * head_dim;
            for (std::size_t j = 0; j < head_dim; ++j) {
                acc += s_row[j] * k_norm[j];
            }
            pred_v[i] = alpha * acc;
        }

        // 3. Обновляем матрицу памяти по правилу Дельта и одновременно считываем S_new * q_norm
        for (std::size_t i = 0; i < head_dim; ++i) {
            const float delta_err = beta * (v_h[i] - pred_v[i]);
            float* s_row = S + i * head_dim;
            float read_acc = 0.0f;
            for (std::size_t j = 0; j < head_dim; ++j) {
                const float s_new = alpha * s_row[j] + delta_err * k_norm[j];
                s_row[j] = s_new;
                read_acc += s_new * q_norm[j];
            }
            // Выходной SiLU-вентиль
            const float zg = z_h[i];
            const float silu_z = zg / (1.0f + std::exp(-zg));
            out_h[i] = read_acc * silu_z;
        }
    }
}

void titans_surprise_deltanet_step_cpu_f32(
    float* state_matrix,
    float* momentum_matrix,
    float* out,
    const float* q,
    const float* k,
    const float* v,
    const float* z_gate,
    const float* decay_alpha,
    const float* delta_beta,
    float eta_momentum,
    std::size_t num_heads,
    std::size_t head_dim
) noexcept {
    std::vector<float> q_norm(head_dim);
    std::vector<float> k_norm(head_dim);
    std::vector<float> pred_v(head_dim);

    for (std::size_t h = 0; h < num_heads; ++h) {
        float* S = state_matrix + h * head_dim * head_dim;
        float* M = momentum_matrix + h * head_dim * head_dim;
        const float* q_h = q + h * head_dim;
        const float* k_h = k + h * head_dim;
        const float* v_h = v + h * head_dim;
        const float* z_h = z_gate + h * head_dim;
        float* out_h = out + h * head_dim;

        float q_sq = 1e-6f;
        float k_sq = 1e-6f;
        for (std::size_t j = 0; j < head_dim; ++j) {
            q_sq += q_h[j] * q_h[j];
            k_sq += k_h[j] * k_h[j];
        }
        const float inv_q = 1.0f / std::sqrt(q_sq);
        const float inv_k = 1.0f / std::sqrt(k_sq);
        for (std::size_t j = 0; j < head_dim; ++j) {
            q_norm[j] = q_h[j] * inv_q;
            k_norm[j] = k_h[j] * inv_k;
        }

        const float alpha = decay_alpha[h];
        const float beta  = delta_beta[h];

        for (std::size_t i = 0; i < head_dim; ++i) {
            float acc = 0.0f;
            const float* s_row = S + i * head_dim;
            for (std::size_t j = 0; j < head_dim; ++j) {
                acc += s_row[j] * k_norm[j];
            }
            pred_v[i] = alpha * acc;
        }

        // Правило Google DeepMind Titans: импульс удивления M_t накапливает важные ошибки предсказания!
        for (std::size_t i = 0; i < head_dim; ++i) {
            const float surprise_err = beta * (v_h[i] - pred_v[i]);
            float* s_row = S + i * head_dim;
            float* m_row = M + i * head_dim;
            float read_acc = 0.0f;
            for (std::size_t j = 0; j < head_dim; ++j) {
                const float m_new = eta_momentum * m_row[j] + surprise_err * k_norm[j];
                const float s_new = alpha * s_row[j] + m_new;
                m_row[j] = m_new;
                s_row[j] = s_new;
                read_acc += s_new * q_norm[j];
            }
            const float zg = z_h[i];
            out_h[i] = read_acc * (zg / (1.0f + std::exp(-zg)));
        }
    }
}

void chimera_attention_head_cpu_f32(
    float* head_out,
    const float* q_head,
    const float* k_cache_head,
    const float* v_cache_head,
    std::size_t seq_len,
    std::size_t head_dim,
    float sink_bias,
    float head_gate_logit,
    bool apply_irope_temp_scale
) noexcept {
    if (seq_len == 0) return;

    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
    // Масштабирование температуры Llama 4 iRoPE для сохранения чёткости на длинном контексте (>4096 токенов)
    float temp_scale = 1.0f;
    if (apply_irope_temp_scale) {
        const float block_idx = static_cast<float>((seq_len - 1) / 4096ULL);
        temp_scale = 1.0f + 0.1f * std::log(block_idx + 1.0f);
    }

    std::vector<float> scores(seq_len);
    float max_logit = sink_bias; // Учитываем обучаемый sink_bias (OpenAI gpt-oss) в численно стабильном max!

    for (std::size_t t = 0; t < seq_len; ++t) {
        const float* k_t = k_cache_head + t * head_dim;
        float dot = 0.0f;
        for (std::size_t d = 0; d < head_dim; ++d) {
            dot += q_head[d] * k_t[d];
        }
        const float z = dot * inv_sqrt_d * temp_scale;
        scores[t] = z;
        if (z > max_logit) max_logit = z;
    }

    // Off-by-one Softmax с обучаемым Attention Sink в знаменателе
    float denom = std::exp(sink_bias - max_logit);
    for (std::size_t t = 0; t < seq_len; ++t) {
        scores[t] = std::exp(scores[t] - max_logit);
        denom += scores[t];
    }
    const float inv_denom = 1.0f / denom;

    // Sigmoid Output Gate (Qwen3-Next Best Paper): подавляет паразитные активации головы
    const float sigmoid_gate = 1.0f / (1.0f + std::exp(-head_gate_logit));

    for (std::size_t d = 0; d < head_dim; ++d) {
        head_out[d] = 0.0f;
    }
    for (std::size_t t = 0; t < seq_len; ++t) {
        const float p = scores[t] * inv_denom * sigmoid_gate;
        const float* v_t = v_cache_head + t * head_dim;
        for (std::size_t d = 0; d < head_dim; ++d) {
            head_out[d] += p * v_t[d];
        }
    }
}

void moe_auxfree_topk_router_cpu_f32(
    std::uint32_t* out_expert_indices,
    float* out_expert_weights,
    const float* router_logits,
    const float* aux_free_bias,
    std::size_t num_experts,
    std::size_t top_k
) noexcept {
    struct Candidate {
        float selection_score;
        float clean_logit;
        std::uint32_t idx;
    };

    std::vector<Candidate> cands(num_experts);
    for (std::size_t e = 0; e < num_experts; ++e) {
        cands[e] = Candidate{
            .selection_score = router_logits[e] + aux_free_bias[e],
            .clean_logit = router_logits[e],
            .idx = static_cast<std::uint32_t>(e),
        };
    }

    const std::size_t k = std::min(top_k, num_experts);
    std::partial_sort(
        cands.begin(),
        cands.begin() + static_cast<std::ptrdiff_t>(k),
        cands.end(),
        [](const Candidate& a, const Candidate& b) {
            return a.selection_score > b.selection_score;
        }
    );

    // Softmax-after-TopK только по чистым логитам выбранных экспертов (OpenAI gpt-oss + DeepSeek-V3)
    float max_clean = cands[0].clean_logit;
    for (std::size_t i = 1; i < k; ++i) {
        if (cands[i].clean_logit > max_clean) max_clean = cands[i].clean_logit;
    }

    float sum_exp = 0.0f;
    for (std::size_t i = 0; i < k; ++i) {
        out_expert_indices[i] = cands[i].idx;
        out_expert_weights[i] = std::exp(cands[i].clean_logit - max_clean);
        sum_exp += out_expert_weights[i];
    }
    const float inv_sum = 1.0f / sum_exp;
    for (std::size_t i = 0; i < k; ++i) {
        out_expert_weights[i] *= inv_sum;
    }
}

namespace {

// Таблица OCP MXFP4 (E2M1): младшие 3 бита задают модуль {0, 0.5, 1, 1.5, 2, 3, 4, 6}, бит 3 — знак!
constexpr std::array<float, 16> kE2M1DecodeLut = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

[[nodiscard]] std::uint8_t encode_e2m1_nibble(float scaled) noexcept {
    const std::uint8_t sign = (scaled < 0.0f) ? 8U : 0U;
    const float a = std::fabs(scaled);
    std::uint8_t mag = 0U;
    if      (a < 0.25f) mag = 0U;
    else if (a < 0.75f) mag = 1U;
    else if (a < 1.25f) mag = 2U;
    else if (a < 1.75f) mag = 3U;
    else if (a < 2.50f) mag = 4U;
    else if (a < 3.50f) mag = 5U;
    else if (a < 5.00f) mag = 6U;
    else                mag = 7U;
    return static_cast<std::uint8_t>(sign | mag);
}

[[nodiscard]] inline float decode_e8m0_scale(std::uint8_t exp_biased) noexcept {
    if (exp_biased == 0U) return 0.0f;
    const std::uint32_t f_bits = static_cast<std::uint32_t>(exp_biased) << 23U;
    return std::bit_cast<float>(f_bits);
}

} // namespace

std::uint16_t f32_to_bf16_bits(float v) noexcept {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(v);
    // Round-to-nearest-even для BFloat16
    const std::uint32_t lsb = (bits >> 16U) & 1U;
    const std::uint32_t rounding_bias = 0x7FFFU + lsb;
    return static_cast<std::uint16_t>((bits + rounding_bias) >> 16U);
}

float bf16_bits_to_f32(std::uint16_t bits) noexcept {
    const std::uint32_t f_bits = static_cast<std::uint32_t>(bits) << 16U;
    return std::bit_cast<float>(f_bits);
}

void pack_row_f32_to_mxfp4(
    std::uint8_t* out_packed,
    const float* in_row,
    std::size_t cols
) noexcept {
    const std::size_t num_blocks = (cols + 31ULL) / 32ULL;
    for (std::size_t b = 0; b < num_blocks; ++b) {
        const std::size_t base = b * 32ULL;
        float max_abs = 0.0f;
        for (std::size_t i = 0; i < 32ULL && (base + i) < cols; ++i) {
            max_abs = std::max(max_abs, std::fabs(in_row[base + i]));
        }

        std::uint8_t* blk = out_packed + b * 17ULL;
        if (max_abs < 1e-30f) {
            std::memset(blk, 0, 17ULL);
            continue;
        }

        // Подбираем степень двойки E8M0 так, чтобы max_abs / 6.0 укладывался в диапазон E2M1 [0..6]
        int exp2 = 0;
        (void)std::frexp(max_abs / 6.0f, &exp2);
        const int biased = std::clamp(exp2 + 127, 1, 254);
        const auto exp_byte = static_cast<std::uint8_t>(biased);
        const float inv_scale = 1.0f / decode_e8m0_scale(exp_byte);

        blk[0] = exp_byte;
        for (std::size_t pair = 0; pair < 16ULL; ++pair) {
            const std::size_t idx0 = base + pair * 2ULL;
            const std::size_t idx1 = idx0 + 1ULL;
            const float v0 = (idx0 < cols) ? (in_row[idx0] * inv_scale) : 0.0f;
            const float v1 = (idx1 < cols) ? (in_row[idx1] * inv_scale) : 0.0f;
            const std::uint8_t lo = encode_e2m1_nibble(v0);
            const std::uint8_t hi = encode_e2m1_nibble(v1);
            blk[1ULL + pair] = static_cast<std::uint8_t>(lo | (hi << 4U));
        }
    }
}

void gemv_f32_subspace_cpu(
    float* out,
    const float* weight,
    const float* x,
    std::size_t out_rows,
    std::size_t full_cols,
    std::size_t active_cols
) noexcept {
    const std::size_t cols = std::min(full_cols, active_cols);
    for (std::size_t r = 0; r < out_rows; ++r) {
        const float* w_row = weight + r * full_cols;
        float acc = 0.0f;
        for (std::size_t c = 0; c < cols; ++c) {
            acc += w_row[c] * x[c];
        }
        out[r] = acc;
    }
}

void gemv_bf16_subspace_cpu(
    float* out,
    const std::uint16_t* weight_bf16,
    const float* x,
    std::size_t out_rows,
    std::size_t full_cols,
    std::size_t active_cols
) noexcept {
    const std::size_t cols = std::min(full_cols, active_cols);
    for (std::size_t r = 0; r < out_rows; ++r) {
        const std::uint16_t* w_row = weight_bf16 + r * full_cols;
        float acc = 0.0f;
        for (std::size_t c = 0; c < cols; ++c) {
            acc += bf16_bits_to_f32(w_row[c]) * x[c];
        }
        out[r] = acc;
    }
}

void gemv_mxfp4_subspace_cpu(
    float* out,
    const std::uint8_t* weight_mxfp4,
    const float* x,
    std::size_t out_rows,
    std::size_t full_cols,
    std::size_t active_cols
) noexcept {
    const std::size_t cols = std::min(full_cols, active_cols);
    const std::size_t full_blocks = (full_cols + 31ULL) / 32ULL;
    const std::size_t active_blocks = (cols + 31ULL) / 32ULL;
    const std::size_t row_stride_bytes = full_blocks * 17ULL;

    for (std::size_t r = 0; r < out_rows; ++r) {
        const std::uint8_t* row_ptr = weight_mxfp4 + r * row_stride_bytes;
        float acc = 0.0f;
        for (std::size_t b = 0; b < active_blocks; ++b) {
            const std::uint8_t* blk = row_ptr + b * 17ULL;
            const float scale = decode_e8m0_scale(blk[0]);
            if (scale == 0.0f) continue;

            const std::size_t base = b * 32ULL;
            float block_dot = 0.0f;
            for (std::size_t pair = 0; pair < 16ULL; ++pair) {
                const std::size_t c0 = base + pair * 2ULL;
                if (c0 >= cols) break;
                const std::uint8_t packed = blk[1ULL + pair];
                block_dot += kE2M1DecodeLut[packed & 0x0FU] * x[c0];
                if (c0 + 1ULL < cols) {
                    block_dot += kE2M1DecodeLut[(packed >> 4U) & 0x0FU] * x[c0 + 1ULL];
                }
            }
            acc += scale * block_dot;
        }
        out[r] = acc;
    }
}

} // namespace fable::kernels
