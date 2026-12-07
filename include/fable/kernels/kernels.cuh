#pragma once

#include <cstddef>
#include <cstdint>

namespace fable::kernels {

// ============================================================================
// Ядра архитектуры Fable-Chimera (Сборная лучших практик 2025–2026):
// Qwen3.5 + DeepSeek-V3/V3.2 + OpenAI gpt-oss + Llama 4 + Gemma 3
// ============================================================================

// 1A. Классический RMSNorm: out[i] = (x[i] / rms(x)) * weight[i]
void rmsnorm_cpu_f32(
    float* out,
    const float* x,
    const float* weight,
    std::size_t rows,
    std::size_t hidden_dim,
    float eps
) noexcept;

// 1B. Zero-Centered RMSNorm (Qwen3-Next / Gemma 3): out[i] = (x[i] / rms(x)) * (1.0f + weight[i])
// Защищает масштаб весов от деградации при Weight Decay и снижает дрейф активаций в FP4/FP8!
void rmsnorm_zero_centered_cpu_f32(
    float* out,
    const float* x,
    const float* weight,
    std::size_t rows,
    std::size_t hidden_dim,
    float eps
) noexcept;

// 2. RoPE (Rotary Positional Embedding) — поддерживает двухчастотный режим Gemma 3 (10K local / 1M global)
void rope_inplace_cpu_f32(
    float* q_or_k,
    std::size_t num_heads,
    std::size_t head_dim,
    std::size_t token_pos,
    float rope_theta
) noexcept;

// 3A. Стандартный Fused SwiGLU
void fused_swiglu_cpu_f32(
    float* out,
    const float* gate,
    const float* up,
    std::size_t num_elements
) noexcept;

// 3B. Clipped Fused SwiGLU (OpenAI gpt-oss): ограничивает SiLU(gate) и up в диапазоне [-clip_limit, +clip_limit] (обычно ±7.0)
// Гарантирует отсутствие переполнений (NaN/Inf) перед умножением на MXFP4 / NVFP4 веса экспертов!
void clipped_swiglu_cpu_f32(
    float* out,
    const float* gate,
    const float* up,
    std::size_t num_elements,
    float clip_limit = 7.0f
) noexcept;

// 4. Gated DeltaNet Recurrent Step (Qwen3.5 / Kimi Linear — 75% слоёв модели, O(1) память!):
// Выполняет L2-нормировку q и k, затем обновляет матрицу памяти головы S [d, d] по правилу Дельта:
//   S_new = decay * S_old + beta * (v - decay * (S_old * k_norm)) * k_norm^T
//   out   = (S_new * q_norm) * silu(z_gate)
void gated_deltanet_step_cpu_f32(
    float* state_matrix,       // [num_heads, head_dim, head_dim] — обновляется in-place!
    float* out,                // [num_heads, head_dim]
    const float* q,            // [num_heads, head_dim]
    const float* k,            // [num_heads, head_dim]
    const float* v,            // [num_heads, head_dim]
    const float* z_gate,       // [num_heads, head_dim]
    const float* decay_alpha,  // [num_heads] в (0, 1) — Mamba-style затухание
    const float* delta_beta,   // [num_heads] в (0, 1) — скорость перезаписи по правилу Дельта
    std::size_t num_heads,
    std::size_t head_dim
) noexcept;

// 4B. Titans Surprise-Driven DeltaNet Step (Google DeepMind Titans + Qwen3.5):
// Добавляет матрицу импульса удивления momentum_matrix M_t:
//   E_t   = beta * (v - alpha * (S_{t-1} * k_norm)) * k_norm^T
//   M_t   = eta_momentum * M_{t-1} + E_t
//   S_t   = alpha * S_{t-1} + M_t
// Позволяет впечатывать редкие факты, ключи и определения типов на длинной дистанции!
void titans_surprise_deltanet_step_cpu_f32(
    float* state_matrix,       // [num_heads, head_dim, head_dim]
    float* momentum_matrix,    // [num_heads, head_dim, head_dim]
    float* out,                // [num_heads, head_dim]
    const float* q,
    const float* k,
    const float* v,
    const float* z_gate,
    const float* decay_alpha,
    const float* delta_beta,
    float eta_momentum,        // Коэффициент импульса удивления (например, 0.6f)
    std::size_t num_heads,
    std::size_t head_dim
) noexcept;

// 5. Chimera Global Attention Step для одной головы (объединяет 3 лучшие практики):
//   • Llama 4 iRoPE Temperature Scaling: масштабирует логиты на 1 + alpha * ln(floor(pos / L0) + 1)
//   • OpenAI gpt-oss Learned Attention Sink: добавляет exp(sink_bias) в знаменатель Softmax
//   • Qwen3-Next Sigmoid Output Gate: умножает итоговый контекст-вектор головы на sigmoid(head_gate_logit)
void chimera_attention_head_cpu_f32(
    float* head_out,           // [head_dim]
    const float* q_head,       // [head_dim]
    const float* k_cache_head, // [seq_len, head_dim]
    const float* v_cache_head, // [seq_len, head_dim]
    std::size_t seq_len,
    std::size_t head_dim,
    float sink_bias,           // Обучаемый sink-логит головы (gpt-oss)
    float head_gate_logit,     // Вентиль подавления шума головы (Qwen3-Next)
    bool apply_irope_temp_scale = true
) noexcept;

// 6. DeepSeek-V3 Aux-Loss-Free MoE Router + OpenAI Softmax-after-TopK:
// Выбирает top_k экспертов по (router_logits[e] + aux_free_bias[e]),
// но веса смешивания считает через чистый Softmax только по неискажённым логитам выбранных экспертов!
void moe_auxfree_topk_router_cpu_f32(
    std::uint32_t* out_expert_indices, // [top_k]
    float* out_expert_weights,         // [top_k]
    const float* router_logits,        // [num_experts]
    const float* aux_free_bias,        // [num_experts]
    std::size_t num_experts,
    std::size_t top_k
) noexcept;

// 7. Конвертация BFloat16 <-> FP32 и упаковка OCP MXFP4_E2M1 (32 числа -> 17 байт: 1B E8M0 + 16B нибблов E2M1)
[[nodiscard]] std::uint16_t f32_to_bf16_bits(float v) noexcept;
[[nodiscard]] float bf16_bits_to_f32(std::uint16_t bits) noexcept;

void pack_row_f32_to_mxfp4(
    std::uint8_t* out_packed,   // [(cols + 31) / 32 * 17] байт
    const float* in_row,        // [cols]
    std::size_t cols
) noexcept;

// 8. Боевые матрично-векторные ядра (GEMV) с поддержкой Matryoshka Subspace (Теория IX: active_cols <= full_cols)
void gemv_f32_subspace_cpu(
    float* out,                 // [out_rows]
    const float* weight,        // [out_rows, full_cols]
    const float* x,             // [full_cols]
    std::size_t out_rows,
    std::size_t full_cols,
    std::size_t active_cols     // Срез подпространства Матрёшки d(t) <= full_cols
) noexcept;

void gemv_bf16_subspace_cpu(
    float* out,                 // [out_rows]
    const std::uint16_t* weight_bf16, // [out_rows, full_cols]
    const float* x,             // [full_cols]
    std::size_t out_rows,
    std::size_t full_cols,
    std::size_t active_cols
) noexcept;

void gemv_mxfp4_subspace_cpu(
    float* out,                 // [out_rows]
    const std::uint8_t* weight_mxfp4, // [out_rows, blocks_per_row * 17]
    const float* x,             // [full_cols]
    std::size_t out_rows,
    std::size_t full_cols,
    std::size_t active_cols
) noexcept;

#if defined(FABLE_ENABLE_CUDA)
void rmsnorm_cuda_f32(
    float* d_out,
    const float* d_x,
    const float* d_weight,
    std::size_t rows,
    std::size_t hidden_dim,
    float eps,
    bool zero_centered = true,
    void* cuda_stream = nullptr
);

void rope_inplace_cuda_f32(
    float* d_q_or_k,
    std::size_t num_heads,
    std::size_t head_dim,
    std::size_t token_pos,
    float rope_theta,
    void* cuda_stream = nullptr
);

void clipped_swiglu_cuda_f32(
    float* d_out,
    const float* d_gate,
    const float* d_up,
    std::size_t num_elements,
    float clip_limit = 7.0f,
    void* cuda_stream = nullptr
);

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
    void* cuda_stream = nullptr
);

void gemv_mxfp4_subspace_cuda_f32(
    float* d_out,
    const std::uint8_t* d_weight_mxfp4,
    const float* d_x,
    std::size_t out_rows,
    std::size_t full_cols,
    std::size_t active_cols,
    void* cuda_stream = nullptr
);
#endif

} // namespace fable::kernels
