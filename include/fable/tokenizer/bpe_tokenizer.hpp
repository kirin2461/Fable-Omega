#pragma once

#include "fable/core/status.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace fable {

struct SpecialTokenIds {
    std::uint32_t bos_id = 0;
    std::uint32_t eos_id = 1;
    std::uint32_t im_start_id = 2;
    std::uint32_t im_end_id = 3;
    std::uint32_t think_open_id = 4;
    std::uint32_t think_close_id = 5;
};

// Настоящий Zero-Dependency Byte-Level BPE токенизатор, совместимый с HuggingFace tokenizer.json
// (формат Qwen3 / DeepSeek-V3 / Llama-3/4: обратимая таблица GPT-2 Byte-to-Unicode + BPE merges + AddedTokens).
class BpeTokenizer {
public:
    BpeTokenizer();

    // Загрузка стандартного HuggingFace tokenizer.json с диска
    [[nodiscard]] static Result<BpeTokenizer> from_json_file(const std::filesystem::path& path);

    // Сборка самодостаточного эталонного Byte-Level BPE словаря Fable-Omega (русский + английский + C++23/CUDA + <think>)
    [[nodiscard]] static BpeTokenizer build_fable_omega_default();

    // Сохранение словаря в стандартный формат HuggingFace tokenizer.json
    [[nodiscard]] Status save_to_json_file(const std::filesystem::path& path) const;

    // Кодирование произвольной UTF-8 строки (включая спецтокены <|im_start|>, <think>, </think>) в массив ID
    [[nodiscard]] std::vector<std::uint32_t> encode(std::string_view text) const;

    // Потоковое декодирование одного токена или последовательности токенов обратно в чистый UTF-8
    [[nodiscard]] std::string decode_token(std::uint32_t token_id, bool skip_control_tokens = false) const;
    [[nodiscard]] std::string decode(std::span<const std::uint32_t> ids, bool skip_control_tokens = false) const;

    [[nodiscard]] std::optional<std::uint32_t> token_to_id(std::string_view raw_piece) const;
    [[nodiscard]] std::size_t vocab_size() const noexcept { return id_to_token_.size(); }
    [[nodiscard]] const SpecialTokenIds& special_ids() const noexcept { return special_; }

    // Оборачивание пользовательского запроса в ChatML-шаблон рассуждающей модели (<|im_start|>user...<think>)
    [[nodiscard]] std::string format_chat_prompt(
        std::string_view system_prompt,
        std::string_view user_prompt,
        bool force_open_think = true
    ) const;

private:
    struct PairHash {
        [[nodiscard]] std::size_t operator()(const std::pair<std::string, std::string>& p) const noexcept {
            const std::size_t h1 = std::hash<std::string>{}(p.first);
            const std::size_t h2 = std::hash<std::string>{}(p.second);
            return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6U) + (h1 >> 2U));
        }
    };

    void init_gpt2_byte_tables();
    [[nodiscard]] std::vector<std::uint32_t> encode_ordinary_span(std::string_view span_bytes) const;
    void refresh_special_ids();

    // Таблицы обратимого кодирования байтов GPT-2 (0..255 <-> UTF-8 символ)
    std::vector<std::string> byte_to_unicode_; // [256]
    std::unordered_map<std::string, std::uint8_t> unicode_to_byte_;

    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, std::uint32_t> token_to_id_;
    std::vector<std::pair<std::string, std::string>> merge_list_;
    std::unordered_map<std::pair<std::string, std::string>, std::size_t, PairHash> merge_ranks_;
    std::vector<std::pair<std::string, std::uint32_t>> special_tokens_; // Отсортированы по убыванию длины
    SpecialTokenIds special_{};
};

} // namespace fable
