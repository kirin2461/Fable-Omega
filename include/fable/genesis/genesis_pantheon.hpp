#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace fable::genesis {

// ============================================================================
// ПОЛНЫЙ НАБОР МЕХАНИЗМОВ FABLE-OMEGA (#4 .. #12)
// Дополняет genesis_innovations.hpp (#1 SEEK, #2 LSEP-MoE, #3 ELMP)
// ============================================================================

// ----------------------------------------------------------------------------
// #4. RSJ: Ring State Journal (Мгновенный O(1) откат рекуррентной памяти S_t
// при проверке пачки спекулятивных токенов от MTP-головы!)
// ----------------------------------------------------------------------------
template <std::size_t RingSlots = 4>
class RingStateJournal {
public:
    explicit RingStateJournal(std::size_t state_floats)
        : state_floats_(state_floats) {
        for (auto& slot : slots_) {
            slot.resize(state_floats_, 0.0f);
        }
    }

    // Сохраняет снимок матрицы S_t и длины Episodic Vault перед спекулятивным шагом k
    void record_snapshot(std::size_t step_offset, std::span<const float> state, std::size_t vault_len) {
        const std::size_t idx = step_offset % RingSlots;
        std::copy(state.begin(), state.end(), slots_[idx].begin());
        vault_lengths_[idx] = vault_len;
    }

    // Мгновенный откат к последнему принятому токену accepted_offset!
    std::size_t rollback(std::size_t accepted_offset, std::span<float> dst_state) const {
        const std::size_t idx = accepted_offset % RingSlots;
        std::copy(slots_[idx].begin(), slots_[idx].end(), dst_state.begin());
        return vault_lengths_[idx];
    }

private:
    std::size_t state_floats_ = 0;
    std::array<std::vector<float>, RingSlots> slots_{};
    std::array<std::size_t, RingSlots> vault_lengths_{};
};

// ----------------------------------------------------------------------------
// #5. STDC: Surprise-Triggered Dynamic Concept Merging
// Сжимает предсказуемые цепочки субтокенов (например "std", "::", "vector") в
// один Макро-Концепт внутри средних слоёв 2..45 с обратным Unpool на выходе!
// ----------------------------------------------------------------------------
struct ConceptSpan {
    std::size_t token_begin = 0;
    std::size_t token_end = 0; // не включительно
};

struct StdcCompressionResult {
    std::vector<float> macro_concepts; // [num_concepts, hidden_dim]
    std::vector<ConceptSpan> spans;    // Карта обратного разжатия Unpool
};

class DynamicConceptMerger {
public:
    static StdcCompressionResult compress_sequence(
        std::span<const float> token_states, // [seq_len, hidden_dim]
        std::span<const float> token_surprises,
        std::size_t hidden_dim,
        float merge_surprise_threshold = 0.22f,
        std::size_t max_group_len = 4
    ) {
        const std::size_t seq_len = token_surprises.size();
        StdcCompressionResult out;
        if (seq_len == 0) return out;

        std::size_t t = 0;
        while (t < seq_len) {
            std::size_t end = t + 1;
            // Объединяем подряд идущие предсказуемые субтокены в единый макро-концепт
            while (end < seq_len && (end - t) < max_group_len &&
                   token_surprises[end] < merge_surprise_threshold &&
                   token_surprises[t] < merge_surprise_threshold) {
                ++end;
            }

            out.spans.push_back(ConceptSpan{t, end});
            const std::size_t prev_size = out.macro_concepts.size();
            out.macro_concepts.resize(prev_size + hidden_dim, 0.0f);
            float* dst = out.macro_concepts.data() + prev_size;

            float weight_sum = 0.0f;
            for (std::size_t k = t; k < end; ++k) {
                const float w = token_surprises[k] + 0.05f;
                weight_sum += w;
                const float* src = token_states.data() + k * hidden_dim;
                for (std::size_t d = 0; d < hidden_dim; ++d) {
                    dst[d] += w * src[d];
                }
            }
            const float inv_w = 1.0f / weight_sum;
            for (std::size_t d = 0; d < hidden_dim; ++d) {
                dst[d] *= inv_w;
            }
            t = end;
        }
        return out;
    }

    // Восстанавливает полное посимвольное разрешение перед финальным слоем через остаточный мост!
    static std::vector<float> unpool_with_skip(
        const StdcCompressionResult& compressed,
        std::span<const float> early_token_states, // сохранённые векторы слоя 1 [seq_len, hidden_dim]
        std::size_t hidden_dim
    ) {
        std::vector<float> restored(early_token_states.begin(), early_token_states.end());
        for (std::size_t c = 0; c < compressed.spans.size(); ++c) {
            const float* macro_vec = compressed.macro_concepts.data() + c * hidden_dim;
            for (std::size_t t = compressed.spans[c].token_begin; t < compressed.spans[c].token_end; ++t) {
                float* dst = restored.data() + t * hidden_dim;
                for (std::size_t d = 0; d < hidden_dim; ++d) {
                    dst[d] += macro_vec[d];
                }
            }
        }
        return restored;
    }
};

// ----------------------------------------------------------------------------
// #6. SCRoPE: Semantic-Clock Rotary Positional Embedding
// Синтаксические (высокие) частоты крутятся по физическому номеру токена t,
// а дальнобойные (низкие) частоты — по накопленному интегралу удивления!
// ----------------------------------------------------------------------------
class SemanticClockRoPE {
public:
    float advance_clock(float token_surprise) noexcept {
        // Пустые логи/скобки двигают стрелку лишь на 0.02, а ключевые определения — на 1.00!
        semantic_time_ += std::clamp(token_surprise, 0.02f, 1.0f);
        return semantic_time_;
    }

    static void apply_inplace(
        std::span<float> head_vec, // [head_dim]
        std::size_t syntactic_pos,
        float semantic_pos,
        float theta_local = 10000.0f,
        float theta_semantic = 500000.0f
    ) noexcept {
        const std::size_t d = head_vec.size();
        const std::size_t half = d / 2;
        const std::size_t split = half / 2; // Первая четверть пар — синтаксис, вторая — семантическое время!

        for (std::size_t i = 0; i < half; ++i) {
            const bool is_syntactic_band = (i < split);
            const float theta = is_syntactic_band ? theta_local : theta_semantic;
            const float pos   = is_syntactic_band ? static_cast<float>(syntactic_pos) : semantic_pos;

            const float freq = 1.0f / std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(d));
            const float angle = pos * freq;
            const float c = std::cos(angle);
            const float s = std::sin(angle);

            const float x0 = head_vec[i];
            const float x1 = head_vec[i + half];
            head_vec[i]        = x0 * c - x1 * s;
            head_vec[i + half] = x1 * c + x0 * s;
        }
    }

    [[nodiscard]] float current_semantic_time() const noexcept { return semantic_time_; }

private:
    float semantic_time_ = 0.0f;
};

// ----------------------------------------------------------------------------
// #7. OARS: Orthogonal Adaptive Residual Steering
// Подавляет раздувание нормы остаточного потока и усиливает строго ортогональные
// новые признаки слоя за 0 байт дополнительной памяти!
// ----------------------------------------------------------------------------
inline void apply_oars_residual_update(
    std::span<float> h_stream,
    std::span<const float> layer_delta,
    float parallel_gain = 0.30f,   // Гасит повторное «перекрикивание» уже известных признаков
    float orthogonal_gain = 1.20f  // Поощряет запись новой ортогональной информации!
) noexcept {
    double dot = 0.0;
    double h_norm_sq = 1e-8;
    for (std::size_t i = 0; i < h_stream.size(); ++i) {
        dot += static_cast<double>(layer_delta[i]) * static_cast<double>(h_stream[i]);
        h_norm_sq += static_cast<double>(h_stream[i]) * static_cast<double>(h_stream[i]);
    }
    const float proj_coeff = static_cast<float>(dot / h_norm_sq);

    for (std::size_t i = 0; i < h_stream.size(); ++i) {
        const float delta_parallel = proj_coeff * h_stream[i];
        const float delta_ortho    = layer_delta[i] - delta_parallel;
        h_stream[i] += parallel_gain * delta_parallel + orthogonal_gain * delta_ortho;
    }
}

// ----------------------------------------------------------------------------
// #8. HBGQ: Fast Walsh-Hadamard Transform (FWHT) + Dual-Grid (4-bit + 2-bit Residual)
// Размазывает выбросы весов по блоку 32 элементов без умножений и добирает остаток 2-битной сеткой!
// ----------------------------------------------------------------------------
class HadamardDualGridQuantizer {
public:
    // Быстрое ортогональное преобразование Уолша–Адамара in-place для блока степени двойки (например N=32)
    static void fwht_inplace_normalized(std::span<float> block) noexcept {
        const std::size_t n = block.size();
        for (std::size_t len = 1; 2 * len <= n; len <<= 1) {
            for (std::size_t i = 0; i < n; i += 2 * len) {
                for (std::size_t j = 0; j < len; ++j) {
                    const float u = block[i + j];
                    const float v = block[i + j + len];
                    block[i + j]       = u + v;
                    block[i + j + len] = u - v;
                }
            }
        }
        const float inv_sqrt_n = 1.0f / std::sqrt(static_cast<float>(n));
        for (float& x : block) x *= inv_sqrt_n;
    }

    struct QuantErrorReport {
        float mse_naive_4bit = 0.0f;
        float mse_hadamard_4bit = 0.0f;
        float mse_hadamard_dual_4plus2bit = 0.0f;
    };

    // Демонстрация и верификация выигрыша точности на блоке из 32 весов с жёстким выбросом (outlier)
    [[nodiscard]] static QuantErrorReport benchmark_block32(std::span<const float, 32> weights) noexcept {
        // 1. Наивное 4-битное симметричное квантование (-7..+7)
        float max_abs = 1e-8f;
        for (float w : weights) max_abs = std::max(max_abs, std::abs(w));
        const float scale_naive = max_abs / 7.0f;
        float err_naive = 0.0f;
        for (float w : weights) {
            const float q = std::clamp(std::round(w / scale_naive), -7.0f, 7.0f) * scale_naive;
            err_naive += (w - q) * (w - q);
        }

        // 2. Вращение Адамара H_32 -> 4-битная сетка -> обратное вращение H_32 (ортогонально и самообратно!)
        std::array<float, 32> rot{};
        std::copy(weights.begin(), weights.end(), rot.begin());
        fwht_inplace_normalized(rot);

        float max_rot = 1e-8f;
        for (float w : rot) max_rot = std::max(max_rot, std::abs(w));
        const float scale_rot4 = max_rot / 7.0f;

        std::array<float, 32> deq4{};
        std::array<float, 32> residual{};
        float max_res = 1e-8f;
        for (std::size_t i = 0; i < 32; ++i) {
            deq4[i] = std::clamp(std::round(rot[i] / scale_rot4), -7.0f, 7.0f) * scale_rot4;
            residual[i] = rot[i] - deq4[i];
            max_res = std::max(max_res, std::abs(residual[i]));
        }

        // 3. Вторая 2-битная сетка остатка (-1.5, -0.5, +0.5, +1.5 -> 4 уровня!) для горячих слоёв
        const float scale_res2 = max_res / 1.5f;
        std::array<float, 32> deq_dual{};
        for (std::size_t i = 0; i < 32; ++i) {
            // Квантуем в полуцелые уровни {-1.5, -0.5, +0.5, +1.5}
            const float idx = std::clamp(std::round((residual[i] / (scale_res2 + 1e-12f)) - 0.5f) + 0.5f, -1.5f, 1.5f);
            deq_dual[i] = deq4[i] + idx * scale_res2;
        }

        // Обратное преобразование Адамара (так как H_32^T = H_32!)
        fwht_inplace_normalized(deq4);
        fwht_inplace_normalized(deq_dual);

        float err_had4 = 0.0f;
        float err_dual = 0.0f;
        for (std::size_t i = 0; i < 32; ++i) {
            err_had4 += (weights[i] - deq4[i]) * (weights[i] - deq4[i]);
            err_dual += (weights[i] - deq_dual[i]) * (weights[i] - deq_dual[i]);
        }

        return QuantErrorReport{
            .mse_naive_4bit = err_naive / 32.0f,
            .mse_hadamard_4bit = err_had4 / 32.0f,
            .mse_hadamard_dual_4plus2bit = err_dual / 32.0f,
        };
    }
};

// ----------------------------------------------------------------------------
// #9. CADG: Contrastive Memory-Grounded Decoding Gate
// Подавляет галлюцинации за 1 проход, контрастно усиливая вклад Episodic Vault
// в моменты, когда инерция претрейна противоречит фактам из контекста!
// ----------------------------------------------------------------------------
inline std::vector<float> apply_cadg_grounding_gate(
    std::span<const float> h_prior,       // Априорный поток без чтения из Episodic Vault
    std::span<const float> delta_vault,   // Поправка фактов из Episodic Vault
    float max_contrast_boost = 1.6f
) {
    const std::size_t d = h_prior.size();
    float dot = 0.0f;
    float np = 1e-6f;
    float nv = 1e-6f;
    for (std::size_t i = 0; i < d; ++i) {
        dot += h_prior[i] * delta_vault[i];
        np += h_prior[i] * h_prior[i];
        nv += delta_vault[i] * delta_vault[i];
    }
    // Чем сильнее память противоречит шаблонной привычке (низкий или отрицательный косинус), тем сильнее буст фактов!
    const float cos_align = dot / (std::sqrt(np) * std::sqrt(nv));
    const float conflict_factor = std::clamp(0.5f * (1.0f - cos_align), 0.0f, 1.0f);
    const float vault_gain = 1.0f + max_contrast_boost * conflict_factor;

    std::vector<float> grounded(d);
    for (std::size_t i = 0; i < d; ++i) {
        grounded[i] = h_prior[i] + vault_gain * delta_vault[i];
    }
    return grounded;
}

// ----------------------------------------------------------------------------
// #10. BSMR: Branching Superposition Micro-Rollouts
// Оценивает B=4 короткие параллельные микро-ветки рассуждения (просчитанные за 1 чтение
// весов на Tensor Cores) и выбирает наиболее уверенную и обоснованную фактами!
// ----------------------------------------------------------------------------
struct MicroBranchRollout {
    std::size_t branch_id = 0;
    float mean_logit_margin = 0.0f;    // Уверенность траектории
    float memory_grounding_cos = 0.0f; // Согласованность с фактами Episodic Vault
};

[[nodiscard]] inline std::size_t select_best_micro_rollout(
    std::span<const MicroBranchRollout> branches,
    float grounding_weight = 1.25f
) noexcept {
    std::size_t best_id = 0;
    float best_score = -1e30f;
    for (const auto& b : branches) {
        const float score = b.mean_logit_margin + grounding_weight * b.memory_grounding_cos;
        if (score > best_score) {
            best_score = score;
            best_id = b.branch_id;
        }
    }
    return best_id;
}

// ----------------------------------------------------------------------------
// #11. SATG: Speculative AST & Grammar Suffix Burst
// Детерминированно дописывает однозначные синтаксические хвосты кода/JSON пачкой,
// освобождая 48-слойную нейросеть от посимвольной рутины!
// ----------------------------------------------------------------------------
class SyntaxSuffixAutocompleter {
public:
    [[nodiscard]] static std::string suggest_deterministic_burst(std::string_view generated_prefix) {
        if (generated_prefix.ends_with("std::make_uniq")) {
            return "ue<";
        }
        if (generated_prefix.ends_with("#pragma on")) {
            return "ce\n";
        }
        if (generated_prefix.ends_with(R"({"status": "ok", "result")")) {
            return R"(": )";
        }
        return {};
    }
};

// ----------------------------------------------------------------------------
// #12. FTTLA: Fast Test-Time LoRA Consolidation («Фаза сна» на простое GPU)
// Кристаллизует самые удивительные воспоминания из Episodic Vault в компактный
// низкоранговый адаптер ΔW = B * A^T ранга R без тяжёлого Backprop по всей сети!
// ----------------------------------------------------------------------------
class FastSleepLoRAConsolidator {
public:
    FastSleepLoRAConsolidator(std::size_t dim, std::size_t rank = 4)
        : dim_(dim), rank_(rank), mat_a_(rank * dim, 0.0f), mat_b_(dim * rank, 0.0f) {}

    // Консолидирует набор пар (ключ k, целевой сдвиг delta_v) в ортогонализованный адаптер ранга R
    void consolidate_from_vault(
        std::span<const std::vector<float>> keys,
        std::span<const std::vector<float>> target_deltas,
        float learning_rate = 0.85f
    ) {
        const std::size_t count = std::min({keys.size(), target_deltas.size(), rank_});
        for (std::size_t r = 0; r < count; ++r) {
            // Ортогонализация Грама–Шмидта ключа относительно предыдущих базисных направлений A[0..r-1]
            std::vector<float> basis = keys[r];
            for (std::size_t prev = 0; prev < r; ++prev) {
                float dot = 0.0f;
                for (std::size_t d = 0; d < dim_; ++d) {
                    dot += basis[d] * mat_a_[prev * dim_ + d];
                }
                for (std::size_t d = 0; d < dim_; ++d) {
                    basis[d] -= dot * mat_a_[prev * dim_ + d];
                }
            }
            float norm_sq = 1e-8f;
            for (float v : basis) norm_sq += v * v;
            const float inv_n = 1.0f / std::sqrt(norm_sq);

            for (std::size_t d = 0; d < dim_; ++d) {
                mat_a_[r * dim_ + d] = basis[d] * inv_n;
            }

            // Вычисляем соответствующий столбец B[:, r] с учётом уже записанных рангов
            std::vector<float> current_pred = forward_delta(keys[r]);
            float key_proj = 0.0f;
            for (std::size_t d = 0; d < dim_; ++d) {
                key_proj += mat_a_[r * dim_ + d] * keys[r][d];
            }
            const float inv_proj = (std::abs(key_proj) > 1e-5f) ? (learning_rate / key_proj) : 0.0f;
            for (std::size_t d = 0; d < dim_; ++d) {
                mat_b_[d * rank_ + r] = (target_deltas[r][d] - current_pred[d]) * inv_proj;
            }
        }
    }

    // Применяет персональный адаптер "души" проекта: y_delta = B * (A * x) за O(dim * rank)
    [[nodiscard]] std::vector<float> forward_delta(std::span<const float> x) const {
        std::vector<float> low_rank(rank_, 0.0f);
        for (std::size_t r = 0; r < rank_; ++r) {
            float acc = 0.0f;
            for (std::size_t d = 0; d < dim_; ++d) {
                acc += mat_a_[r * dim_ + d] * x[d];
            }
            low_rank[r] = acc;
        }
        std::vector<float> out(dim_, 0.0f);
        for (std::size_t d = 0; d < dim_; ++d) {
            float acc = 0.0f;
            for (std::size_t r = 0; r < rank_; ++r) {
                acc += mat_b_[d * rank_ + r] * low_rank[r];
            }
            out[d] = acc;
        }
        return out;
    }

    [[nodiscard]] std::size_t adapter_bytes() const noexcept {
        return (mat_a_.size() + mat_b_.size()) * sizeof(float);
    }

private:
    std::size_t dim_ = 64;
    std::size_t rank_ = 4;
    std::vector<float> mat_a_;
    std::vector<float> mat_b_;
};

} // namespace fable::genesis
