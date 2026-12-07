#pragma once

#include "fable/core/dtype.hpp"
#include <cstddef>
#include <cstdint>
#include <string>

namespace fable {

// Тип механизма внимания конкретного слоя в гибридной архитектуре Fable-Chimera-v2
enum class AttentionKind : std::uint8_t {
    FullGQA = 0,            // Классический GQA + QK-Norm + Sigmoid Gate + Learned Sink
    SlidingWindowGQA = 1,   // Оконный GQA (Gemma 3: окно 1024 / gpt-oss: окно 128)
    GatedDeltaNet = 2,      // Линейное рекуррентное внимание O(1) + Titans Surprise Momentum
    LatentMLA = 3,          // Multi-head Latent Attention со сжатым c_KV латентом (DeepSeek-V3 / Kimi K2)
    SharedCrossKV = 4,      // Кросс-слойное чтение готового KV-кэша нижнего блока (Apple AFM 2025 / Microsoft YOCO)
};

// Универсальный конфиг Fable-Chimera-v2 (лучшие практики открытых И закрытых моделей 2025–2026)
struct ModelConfig {
    std::string architecture = "fable_chimera_v2";

    std::size_t vocab_size = 151936;
    std::size_t hidden_size = 2048;
    std::size_t intermediate_size = 6144;
    std::size_t num_hidden_layers = 48;

    // Первые K слоёв остаются плотными (Dense Warmup из DeepSeek-V3)
    std::size_t num_dense_warmup_layers = 2;

    // Гибридное расписание внимания (3:1 -> 3 слоя GatedDeltaNet + 1 слой Global MLA/GQA, как в Qwen3.5)
    bool use_hybrid_deltanet = true;
    bool use_titans_surprise_momentum = true; // Импульс удивления Google DeepMind Titans для долговременной памяти
    std::size_t full_attention_every_n_layers = 4;
    std::size_t deltanet_num_heads = 16;
    std::size_t deltanet_head_dim = 128;

    // Apple Intelligence AFM (2025) + Microsoft YOCO: Cross-Layer KV-Cache Sharing + Early-Exit Prefill!
    // Верхние 37.5% слоёв (например, слои 30..47 из 48) НЕ хранят свой KV-Cache и пропускают Prefill для t < T-1!
    bool use_cross_layer_kv_sharing = false;
    std::size_t kv_sharing_start_layer = 30; // С какого слоя начинается Блок 2 (Cross-Decoder)

    // Параметры глобального внимания (GQA или DeepSeek MLA)
    bool use_mla_latent_kv = false;
    std::size_t mla_kv_lora_rank = 512;
    std::size_t mla_qk_rope_head_dim = 64;
    std::size_t num_attention_heads = 32;
    std::size_t num_key_value_heads = 4;
    std::size_t head_dim = 128;

    // Стабилизаторы внимания (Qwen3-Next + OpenAI gpt-oss + Gemma 3 + Llama 4)
    bool use_zero_centered_rmsnorm = true;
    bool use_learned_attention_sink = true;
    bool use_sigmoid_attn_gate = true;
    bool use_irope_temp_scaling = true;
    float swiglu_clip_limit = 7.0f;

    // Двухчастотный RoPE (Gemma 3: 10K для локальных слоёв, 1M для глобальных)
    std::size_t max_position_embeddings = 131072;
    float rms_norm_eps = 1e-6f;
    float rope_theta_local = 10000.0f;
    float rope_theta_global = 1000000.0f;

    // Параметры Mixture-of-Experts (DeepSeekMoE + OpenAI MXFP4)
    bool is_moe = false;
    std::size_t num_shared_experts = 1;
    std::size_t num_experts = 0;
    std::size_t num_experts_per_tok = 0;
    std::size_t moe_intermediate_size = 0;

    // Встроенный модуль Multi-Token Prediction (DeepSeek-V3: 1.8x self-speculative ускорение)
    std::size_t mtp_num_predict_tokens = 1;

    // Политика квантования под бюджет VRAM RTX 5050 (8 GB)
    DType weight_dtype = DType::MXFP4_E2M1;
    DType kv_cache_dtype = DType::FP8_E4M3;

    [[nodiscard]] constexpr AttentionKind layer_attention_kind(std::size_t layer_idx) const noexcept {
        if (use_cross_layer_kv_sharing && layer_idx >= kv_sharing_start_layer) {
            // В Блоке 2 (Apple AFM / YOCO) глобальные слои переиспользуют KV-кэш Блока 1!
            if (!use_hybrid_deltanet || ((layer_idx + 1) % full_attention_every_n_layers == 0)) {
                return AttentionKind::SharedCrossKV;
            }
            return AttentionKind::GatedDeltaNet;
        }
        if (!use_hybrid_deltanet) {
            return use_mla_latent_kv ? AttentionKind::LatentMLA : AttentionKind::FullGQA;
        }
        if ((layer_idx + 1) % full_attention_every_n_layers == 0) {
            return use_mla_latent_kv ? AttentionKind::LatentMLA : AttentionKind::FullGQA;
        }
        return AttentionKind::GatedDeltaNet;
    }

    // Расчёт памяти состояния (KV-Cache + фиксированные матрицы S_t; слои SharedCrossKV занимают 0 байт кэша!)
    [[nodiscard]] constexpr std::size_t estimate_kv_cache_bytes(std::size_t context_len) const noexcept {
        std::size_t total_bytes = 0;
        for (std::size_t l = 0; l < num_hidden_layers; ++l) {
            const AttentionKind kind = layer_attention_kind(l);
            if (kind == AttentionKind::SharedCrossKV) {
                continue; // 0 байт дополнительного KV-кэша (читает кэш Self-Decoder блока!)
            }
            if (kind == AttentionKind::GatedDeltaNet) {
                const std::size_t state_elems = deltanet_num_heads * deltanet_head_dim * deltanet_head_dim;
                total_bytes += compute_nbytes(state_elems, DType::BF16);
            } else if (kind == AttentionKind::LatentMLA) {
                const std::size_t elems_per_tok = mla_kv_lora_rank + mla_qk_rope_head_dim;
                total_bytes += compute_nbytes(elems_per_tok * context_len, kv_cache_dtype);
            } else {
                const std::size_t elems_per_tok = 2ULL * num_key_value_heads * head_dim;
                total_bytes += compute_nbytes(elems_per_tok * context_len, kv_cache_dtype);
            }
        }
        return total_bytes;
    }

    // Процент вычислений Prefill, который экономится благодаря Early-Exit на верхнем блоке (Apple AFM / YOCO)
    [[nodiscard]] constexpr double estimate_prefill_saved_percent(std::size_t prompt_tokens) const noexcept {
        if (!use_cross_layer_kv_sharing || kv_sharing_start_layer >= num_hidden_layers || prompt_tokens <= 1) {
            return 0.0;
        }
        // Если весь верхний блок — чистый YOCO Cross-Decoder, для первых (T - 1) токенов пропускаются все верхние слои!
        const double skipped_layers = static_cast<double>(num_hidden_layers - kv_sharing_start_layer);
        const double token_ratio = static_cast<double>(prompt_tokens - 1) / static_cast<double>(prompt_tokens);
        return (skipped_layers / static_cast<double>(num_hidden_layers)) * token_ratio * 100.0;
    }
};

} // namespace fable
