#pragma once

#include "fable/browser/browser_engine.hpp"
#include "fable/core/status.hpp"
#include "fable/genesis/genesis_innovations.hpp"
#include "fable/genesis/genesis_pantheon.hpp"
#include "fable/loader/safetensors.hpp"
#include "fable/model/config.hpp"
#include "fable/model/reasoning_stream.hpp"
#include "fable/symbolic/omega_closure_theories.hpp"
#include "fable/symbolic/soar_clips_core.hpp"
#include "fable/tokenizer/bpe_tokenizer.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace fable {

// Точный расчёт раскладки памяти под ноутбучную NVIDIA GeForce RTX 5050 (8 GB GDDR7, sm_120)
struct Rtx5050VramBudgetPlan {
    double total_vram_mib = 8192.0;
    double cuda_driver_and_workspace_mib = 384.0;
    double resident_backbone_and_shared_mib = 0.0;
    double hybrid_kv_and_deltanet_state_mib = 0.0;
    double seek_episodic_vault_mib = 0.0;
    double hot_moe_expert_cache_mib = 0.0;
    double host_pinned_cold_experts_mib = 0.0;
    std::size_t hot_experts_cached_per_layer = 0;
    bool fits_8gb_vram = true;
};

// Совместный Co-Resident бюджет под 8192 MiB GDDR7 (RTX 5050 Laptop):
// LLM (MXFP4_E2M1) + Sber GigaAM-v3 (e2e_rnnt FP16) + Coqui XTTS-v2 (FP16 Streaming) + Native CDP Browser (--disable-gpu)
struct CoResidentVoiceBrowserPlan {
    double total_vram_mib = 8192.0;
    double os_desktop_and_cuda_ctx_mib = 520.0;
    double sber_gigaam_v3_stt_fp16_mib = 480.0;
    double xtts_v2_streaming_fp16_mib = 1780.0;
    double native_browser_cdp_vram_mib = 0.0; // --disable-gpu + C++23 @e1 AX-Distiller в системной RAM
    double llm_weights_mxfp4_mib = 0.0;
    double llm_hybrid_kv_and_vault_mib = 0.0;
    double total_allocated_mib = 0.0;
    double free_headroom_mib = 0.0;
    bool fits_with_voice_and_headroom = false;
};

struct GenerationConfig {
    std::size_t max_new_tokens = 64;
    std::size_t max_thinking_tokens = 48;
    float temperature = 0.0f; // 0.0 = детерминированный жадный/нейро-символьный режим
    float top_p = 0.9f;
    std::uint64_t seed = 42ULL;
    bool enable_neuro_symbolic_shield = true;
    bool wrap_chat_template = true;
};

struct ShieldInterventionEvent {
    std::size_t decode_step = 0;
    std::string blocked_token_text;
    std::string selected_safe_token_text;
    symbolic::SoarImpasseKind impasse = symbolic::SoarImpasseKind::None;
    std::string compiled_soar_chunk_name;
};

struct GenerationResult {
    std::string thinking_trace;
    std::string final_answer;
    omega::EpistemicStatus epistemic_certificate = omega::EpistemicStatus::EmpiricallyGrounded;
    std::size_t prompt_tokens = 0;
    std::size_t generated_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double prefill_tok_per_sec = 0.0;
    double decode_tok_per_sec = 0.0;
    double avg_matryoshka_dim_ratio = 1.0;
    std::size_t moe_vram_cache_hits = 0;
    std::size_t moe_total_dispatches = 0;
    std::size_t symplectic_ponder_steps_run = 0;
    std::size_t clips_deductive_firings = 0;
    std::vector<ShieldInterventionEvent> interventions;
};

using StreamCallback = std::function<void(StreamSegmentKind kind, std::string_view text_delta)>;

// Полноценный сквозной рантайм генерации Fable-Omega v1.0.0:
// Промпт -> Byte-Level BPE -> .safetensors (MXFP4/BF16/F32) -> Titans DeltaNet + Chimera GQA + MoE
// -> SOAR + CLIPS + Curry-Howard + Пучки Чеха + Сертификат Гёделя -> Стриминг <think> и Ответа!
class FableOmegaRuntime {
public:
    FableOmegaRuntime() = default;

    [[nodiscard]] static Result<FableOmegaRuntime> load_from_directory(
        const std::filesystem::path& checkpoint_dir
    );

    [[nodiscard]] static Rtx5050VramBudgetPlan plan_rtx5050_8gb_budget(
        const ModelConfig& cfg,
        std::size_t max_context_len = 32768
    ) noexcept;

    [[nodiscard]] static CoResidentVoiceBrowserPlan plan_coresident_voice_browser_8gb(
        const ModelConfig& cfg,
        std::size_t max_context_len = 16384
    ) noexcept;

    // Полный сброс KV-кэша, матриц DeltaNet и сессионной рабочей памяти для нового диалога
    void reset_session_state();

    // Регистрация локального факта из секции контекста (для проверки когомологий Чеха H^1, Теория VI)
    void register_context_section_fact(std::string section, std::string key, std::string value);

    // Сквозная генерация ответа с потоковым коллбэком
    [[nodiscard]] Result<GenerationResult> generate(
        std::string_view user_prompt,
        const GenerationConfig& gen_cfg = {},
        const StreamCallback& on_stream_chunk = nullptr
    );

    [[nodiscard]] const ModelConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] const BpeTokenizer& tokenizer() const noexcept { return tokenizer_; }
    [[nodiscard]] const SafeTensorsFile& weights() const noexcept { return weights_; }
    [[nodiscard]] symbolic::ClipsReteLtmsEngine& clips_engine() noexcept { return clips_; }
    [[nodiscard]] const symbolic::ClipsReteLtmsEngine& clips_engine() const noexcept { return clips_; }
    [[nodiscard]] browser::NativeBrowserEngine& browser_engine() noexcept { return browser_; }
    [[nodiscard]] const browser::NativeBrowserEngine& browser_engine() const noexcept { return browser_; }

private:
    struct LayerRuntimeState {
        // Для слоёв Titans Gated DeltaNet: фиксированные O(1) матрицы состояния S_t и импульса M_t
        std::vector<float> deltanet_state;
        std::vector<float> deltanet_momentum;

        // Для слоёв Chimera Global GQA: растущий кэш K и V [seq_len, num_kv_heads * head_dim]
        std::vector<float> k_cache;
        std::vector<float> v_cache;
        std::size_t cached_seq_len = 0;

        // Горячий пул экспертов в VRAM (изобретение #02 LSEP)
        std::unordered_set<std::uint32_t> hot_vram_experts;
    };

    // Универсальный линейный вызов y = W * x с поддержкой F32 / BF16 / MXFP4_E2M1 и ширины Матрёшки d(t)
    Status apply_linear_subspace(
        std::string_view tensor_name,
        std::span<float> out,
        std::span<const float> x,
        std::size_t active_in_dim
    ) const;

    // Прямой проход одного токена через все гибридные слои .safetensors -> логиты словаря [vocab_size]
    Result<std::vector<float>> forward_one_token(
        std::uint32_t token_id,
        float surprise_score,
        std::size_t& inout_moe_hits,
        std::size_t& inout_moe_total,
        std::size_t& inout_ponder_steps,
        std::size_t& out_used_dim
    );

    // Автоматический парсинг фактов владения C++ (DeviceBuffer / std::move) и секций контекста из текста запроса
    void ingest_symbolic_grounding_from_prompt(std::string_view prompt_text);

    ModelConfig cfg_{};
    BpeTokenizer tokenizer_{};
    SafeTensorsFile weights_{};

    std::vector<LayerRuntimeState> layer_states_;
    float semantic_clock_pos_ = 0.0f; // Семантические часы #06 SCRoPE

    // Нейро-символьный контур Fable-Omega + вшитый нативный браузерный движок CDP/@e1
    symbolic::ClipsReteLtmsEngine clips_{};
    browser::NativeBrowserEngine browser_{};
    omega::SheafParaconsistentMemory sheaf_memory_{};
    omega::CurryHowardProofState curry_howard_{};
    std::string contested_sheaf_key_;
    std::size_t learned_chunk_counter_ = 0;
};

} // namespace fable
