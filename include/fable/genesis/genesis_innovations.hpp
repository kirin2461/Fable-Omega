#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <unordered_set>
#include <vector>

namespace fable::genesis {

// ============================================================================
// ВНУТРЕННИЕ МЕХАНИЗМЫ АРХИТЕКТУРЫ FABLE-OMEGA:
//   1. SEEK-Memory (Surprise-Evicted Episodic KV)
//   2. LSEP-MoE (Lookahead Speculative Expert Prefetching + Surprise-Adaptive Top-K)
//   3. ELMP (Entropy-Triggered Latent Micro-Pondering: System 1 Latent -> System 2 Symbolic)
// ============================================================================

struct EpisodicEntry {
    std::size_t token_pos = 0;
    float surprise_score = 0.0f;
    std::vector<float> key_norm; // Точный ключ для 100% вспоминания редких фактов / чисел / имён
    std::vector<float> value;    // Точный вектор значения без суперпозиционного размытия
};

struct SeekStepStats {
    float surprise_score = 0.0f;
    bool promoted_to_episodic_vault = false;
    std::size_t current_vault_size = 0;
    std::size_t total_tokens_seen = 0;
};

// ----------------------------------------------------------------------------
// 1. SEEK-Memory: Семантическая матрица O(1) + Эпизодический буфер удивления
// ----------------------------------------------------------------------------
class SeekCognitiveMemory {
public:
    SeekCognitiveMemory(std::size_t head_dim, float surprise_threshold = 0.55f, std::size_t max_vault_capacity = 8192)
        : head_dim_(head_dim),
          surprise_threshold_(surprise_threshold),
          max_vault_capacity_(max_vault_capacity),
          semantic_state_(head_dim * head_dim, 0.0f),
          momentum_state_(head_dim * head_dim, 0.0f) {}

    // Обрабатывает новый токен: обновляет семантическую кору S_t и промоутит в Episodic Vault ТОЛЬКО удивительные токены!
    SeekStepStats observe_and_store(
        std::size_t token_pos,
        std::span<const float> k,
        std::span<const float> v,
        float decay_alpha = 0.98f,
        float delta_beta = 0.80f,
        float momentum_eta = 0.60f
    ) {
        ++total_seen_;

        // L2-нормировка ключа
        std::vector<float> k_norm(head_dim_, 0.0f);
        float k_sq = 1e-6f;
        float v_sq = 1e-6f;
        for (std::size_t i = 0; i < head_dim_; ++i) {
            k_sq += k[i] * k[i];
            v_sq += v[i] * v[i];
        }
        const float inv_k = 1.0f / std::sqrt(k_sq);
        for (std::size_t i = 0; i < head_dim_; ++i) {
            k_norm[i] = k[i] * inv_k;
        }

        // Вычисляем предсказание семантической памяти и ошибку предсказания (Surprise Vector)
        std::vector<float> err(head_dim_, 0.0f);
        float err_sq = 0.0f;
        for (std::size_t i = 0; i < head_dim_; ++i) {
            float pred = 0.0f;
            const float* s_row = semantic_state_.data() + i * head_dim_;
            for (std::size_t j = 0; j < head_dim_; ++j) {
                pred += s_row[j] * k_norm[j];
            }
            err[i] = v[i] - decay_alpha * pred;
            err_sq += err[i] * err[i];
        }

        // Относительная новизна токена U_t = ||v - alpha * S * k||_2 / (||v||_2 + eps)
        const float surprise = std::sqrt(err_sq) / (std::sqrt(v_sq) + 1e-5f);

        // Обновляем фоновую семантическую матрицу S_t с импульсом
        for (std::size_t i = 0; i < head_dim_; ++i) {
            float* s_row = semantic_state_.data() + i * head_dim_;
            float* m_row = momentum_state_.data() + i * head_dim_;
            const float scaled_err = delta_beta * err[i];
            for (std::size_t j = 0; j < head_dim_; ++j) {
                const float m_new = momentum_eta * m_row[j] + scaled_err * k_norm[j];
                m_row[j] = m_new;
                s_row[j] = decay_alpha * s_row[j] + m_new;
            }
        }

        // РЕШЕНИЕ SEEK-ВЕНТИЛЯ: нужно ли сохранить точный слепок токена в Episodic Vault?
        bool promoted = false;
        if (surprise >= surprise_threshold_) {
            promoted = true;
            EpisodicEntry entry{
                .token_pos = token_pos,
                .surprise_score = surprise,
                .key_norm = std::move(k_norm),
                .value = std::vector<float>(v.begin(), v.end()),
            };
            if (vault_.size() < max_vault_capacity_) {
                vault_.push_back(std::move(entry));
            } else {
                // Вытесняем наименее удивительную старую запись, если буфер полон
                auto min_it = std::min_element(
                    vault_.begin(), vault_.end(),
                    [](const EpisodicEntry& a, const EpisodicEntry& b) {
                        return a.surprise_score < b.surprise_score;
                    }
                );
                if (min_it != vault_.end() && surprise > min_it->surprise_score) {
                    *min_it = std::move(entry);
                }
            }
        }

        return SeekStepStats{
            .surprise_score = surprise,
            .promoted_to_episodic_vault = promoted,
            .current_vault_size = vault_.size(),
            .total_tokens_seen = total_seen_,
        };
    }

    // Гибридное чтение: сочетает общий фон S_t * q и точный Softmax с Sink по компактному Episodic Vault!
    [[nodiscard]] std::vector<float> query(std::span<const float> q, float vault_gate = 0.85f, float sink_bias = 0.5f) const {
        std::vector<float> q_norm(head_dim_, 0.0f);
        float q_sq = 1e-6f;
        for (std::size_t i = 0; i < head_dim_; ++i) q_sq += q[i] * q[i];
        const float inv_q = 1.0f / std::sqrt(q_sq);
        for (std::size_t i = 0; i < head_dim_; ++i) q_norm[i] = q[i] * inv_q;

        std::vector<float> out(head_dim_, 0.0f);
        // 1. Семантическое чтение из O(1) матрицы
        for (std::size_t i = 0; i < head_dim_; ++i) {
            const float* s_row = semantic_state_.data() + i * head_dim_;
            float acc = 0.0f;
            for (std::size_t j = 0; j < head_dim_; ++j) acc += s_row[j] * q_norm[j];
            out[i] = (1.0f - vault_gate) * acc;
        }

        if (vault_.empty()) return out;

        // 2. Точное эпизодическое извлечение (только по сохранённым удивительным токенам!)
        const float temp = std::sqrt(static_cast<float>(head_dim_));
        std::vector<float> scores(vault_.size(), 0.0f);
        float max_s = sink_bias;
        for (std::size_t idx = 0; idx < vault_.size(); ++idx) {
            float dot = 0.0f;
            for (std::size_t j = 0; j < head_dim_; ++j) {
                dot += q_norm[j] * vault_[idx].key_norm[j];
            }
            const float s = dot * temp;
            scores[idx] = s;
            if (s > max_s) max_s = s;
        }

        float denom = std::exp(sink_bias - max_s);
        for (float& s : scores) {
            s = std::exp(s - max_s);
            denom += s;
        }
        const float inv_denom = 1.0f / denom;

        for (std::size_t idx = 0; idx < vault_.size(); ++idx) {
            const float w = vault_gate * (scores[idx] * inv_denom);
            for (std::size_t j = 0; j < head_dim_; ++j) {
                out[j] += w * vault_[idx].value[j];
            }
        }
        return out;
    }

    [[nodiscard]] std::size_t vault_size() const noexcept { return vault_.size(); }
    [[nodiscard]] std::size_t total_seen() const noexcept { return total_seen_; }

private:
    std::size_t head_dim_ = 64;
    float surprise_threshold_ = 0.55f;
    std::size_t max_vault_capacity_ = 8192;
    std::size_t total_seen_ = 0;
    std::vector<float> semantic_state_;
    std::vector<float> momentum_state_;
    std::vector<EpisodicEntry> vault_;
};

// ----------------------------------------------------------------------------
// 2. LSEP-MoE: Упреждающая предзагрузка экспертов слоя (l+1) + Адаптивный Top-K
// ----------------------------------------------------------------------------
struct LsepDispatchPlan {
    std::size_t adaptive_k = 0;                     // Сколько routed экспертов реально запускаем (0..max_k)
    std::vector<std::uint32_t> active_experts_now;  // Эксперты текущего слоя l
    std::vector<std::uint32_t> dma_prefetch_next;   // Какие эксперты слоя l+1 нужно УЖЕ качать из DDR5 по PCIe!
    std::size_t vram_cache_hits = 0;                // Сколько нужных экспертов уже оказались в VRAM без ожидания PCIe!
};

class LsepAdaptiveMoEScheduler {
public:
    LsepAdaptiveMoEScheduler(std::size_t max_k, std::span<const std::uint32_t> permanently_resident_vram_experts)
        : max_k_(max_k) {
        for (std::uint32_t id : permanently_resident_vram_experts) {
            vram_resident_.insert(id);
        }
    }

    // Вычисляет адаптивное число экспертов K_t от удивления U_t и планирует упреждающий DMA-трансфер для слоя l+1
    LsepDispatchPlan schedule_layer(
        float token_surprise,
        std::span<const float> current_layer_router_logits,
        std::span<const float> lookahead_next_layer_logits,
        float easy_surprise = 0.20f,
        float hard_surprise = 0.75f
    ) {
        // 1. Эластичный расчёт K_t: на простых токенах (скобки, пробелы) K_t = 0 (работает только Shared Expert в VRAM!)
        const float ratio = std::clamp((token_surprise - easy_surprise) / (hard_surprise - easy_surprise), 0.0f, 1.0f);
        const auto k_now = static_cast<std::size_t>(std::llround(ratio * static_cast<float>(max_k_)));

        auto active_now = pick_top_k_indices(current_layer_router_logits, k_now);

        // Проверяем, сколько из нужных сейчас экспертов уже лежат в VRAM (либо постоянно, либо прилетели с прошлого шага LSEP!)
        std::size_t hits = 0;
        for (std::uint32_t exp_id : active_now) {
            if (vram_resident_.contains(exp_id) || prefetched_staging_buffer_.contains(exp_id)) {
                ++hits;
            }
        }

        // 2. Предсказываем экспертов для СЛЕДУЮЩЕГО слоя (l+1) по текущему остаточному вектору и запускаем асинхронный DMA!
        const std::size_t k_prefetch = std::max<std::size_t>(1, k_now);
        auto predicted_next = pick_top_k_indices(lookahead_next_layer_logits, k_prefetch);

        prefetched_staging_buffer_.clear();
        std::vector<std::uint32_t> dma_queue;
        for (std::uint32_t next_id : predicted_next) {
            if (!vram_resident_.contains(next_id)) {
                dma_queue.push_back(next_id);
                prefetched_staging_buffer_.insert(next_id);
            }
        }

        return LsepDispatchPlan{
            .adaptive_k = k_now,
            .active_experts_now = std::move(active_now),
            .dma_prefetch_next = std::move(dma_queue),
            .vram_cache_hits = hits,
        };
    }

private:
    [[nodiscard]] static std::vector<std::uint32_t> pick_top_k_indices(std::span<const float> logits, std::size_t k) {
        if (k == 0 || logits.empty()) return {};
        const std::size_t actual_k = std::min(k, logits.size());
        std::vector<std::pair<float, std::uint32_t>> pairs(logits.size());
        for (std::size_t i = 0; i < logits.size(); ++i) {
            pairs[i] = {logits[i], static_cast<std::uint32_t>(i)};
        }
        std::partial_sort(
            pairs.begin(),
            pairs.begin() + static_cast<std::ptrdiff_t>(actual_k),
            pairs.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; }
        );
        std::vector<std::uint32_t> res(actual_k);
        for (std::size_t i = 0; i < actual_k; ++i) res[i] = pairs[i].second;
        return res;
    }

    std::size_t max_k_ = 8;
    std::unordered_set<std::uint32_t> vram_resident_;
    std::unordered_set<std::uint32_t> prefetched_staging_buffer_;
};

// ----------------------------------------------------------------------------
// 3. ELMP: Entropy-Triggered Latent Micro-Pondering (Система 1 -> Система 2)
// ----------------------------------------------------------------------------
enum class PonderOutcome : std::uint8_t {
    FastDirectEmit = 0,         // Высокая уверенность сразу: мгновенная выдача токена (0 лишних затрат)
    ResolvedInLatentSpace = 1,  // Сомнение разрешено за 1..M непрерывных микро-тактов БЕЗ словного <think>!
    EscalateToSymbolicThink = 2,// Глубокая развилка: открываем полноценный символьный блок <think>...</think>
};

struct ElmpResult {
    PonderOutcome outcome = PonderOutcome::FastDirectEmit;
    std::size_t latent_micro_steps_used = 0;
    float initial_margin = 0.0f;
    float final_margin = 0.0f;
};

class LatentMicroPonderEngine {
public:
    LatentMicroPonderEngine(
        float confident_margin = 2.2f,
        float symbolic_escalation_margin = 0.85f,
        std::size_t max_latent_steps = 3
    ) noexcept
        : confident_margin_(confident_margin),
          symbolic_escalation_margin_(symbolic_escalation_margin),
          max_latent_steps_(max_latent_steps) {}

    // Вычисляет разрыв уверенности Top-1 минус Top-2 логитов за один линейный проход O(V)
    [[nodiscard]] static float compute_top2_margin(std::span<const float> logits) noexcept {
        if (logits.size() < 2) return 100.0f;
        float top1 = -1e30f;
        float top2 = -1e30f;
        for (float z : logits) {
            if (z > top1) {
                top2 = top1;
                top1 = z;
            } else if (z > top2) {
                top2 = z;
            }
        }
        return top1 - top2;
    }

    // Запускает двухфазный цикл ELMP над скрытым состоянием h_t перед выдачей токена
    template <typename LatentRefineFn, typename ProjectLogitsFn>
    ElmpResult step(
        std::span<float> hidden_state,
        LatentRefineFn&& refine_in_latent_space,
        ProjectLogitsFn&& compute_candidate_logits
    ) const {
        std::vector<float> logits = compute_candidate_logits(hidden_state);
        const float init_margin = compute_top2_margin(logits);

        // Случай 1: модель полностью уверена с первого взгляда -> летим без задержек!
        if (init_margin >= confident_margin_) {
            return ElmpResult{
                .outcome = PonderOutcome::FastDirectEmit,
                .latent_micro_steps_used = 0,
                .initial_margin = init_margin,
                .final_margin = init_margin,
            };
        }

        // Случай 2: локальное сомнение -> крутим непрерывные микро-такты в латентном пространстве R^d!
        float cur_margin = init_margin;
        std::size_t used_steps = 0;
        for (std::size_t m = 0; m < max_latent_steps_; ++m) {
            refine_in_latent_space(hidden_state, m);
            ++used_steps;
            logits = compute_candidate_logits(hidden_state);
            cur_margin = compute_top2_margin(logits);
            if (cur_margin >= confident_margin_) {
                return ElmpResult{
                    .outcome = PonderOutcome::ResolvedInLatentSpace,
                    .latent_micro_steps_used = used_steps,
                    .initial_margin = init_margin,
                    .final_margin = cur_margin,
                };
            }
        }

        // Случай 3: даже после M латентных тактов неопределённость высока -> включаем Систему 2 (<think>)!
        if (cur_margin < symbolic_escalation_margin_) {
            return ElmpResult{
                .outcome = PonderOutcome::EscalateToSymbolicThink,
                .latent_micro_steps_used = used_steps,
                .initial_margin = init_margin,
                .final_margin = cur_margin,
            };
        }

        return ElmpResult{
            .outcome = PonderOutcome::ResolvedInLatentSpace,
            .latent_micro_steps_used = used_steps,
            .initial_margin = init_margin,
            .final_margin = cur_margin,
        };
    }

private:
    float confident_margin_ = 2.2f;
    float symbolic_escalation_margin_ = 0.85f;
    std::size_t max_latent_steps_ = 3;
};

} // namespace fable::genesis
