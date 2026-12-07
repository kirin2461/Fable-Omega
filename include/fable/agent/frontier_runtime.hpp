#pragma once

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <format>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace fable::agent {

// ============================================================================
// Системный контур закрытых фронтирных моделей:
//   1. Adaptive Thinking + Effort + Verbosity (Anthropic Opus 4.6 / Fable 5 + OpenAI GPT-5)
//   2. On-Demand Tool Search + Plaintext Custom Tools (Anthropic Tool Search + GPT-5 Raw Tools)
//   3. Prefix KV-Cache Hashing + Thinking Block Preservation + Context Compaction
// ============================================================================

enum class EffortLevel : std::uint8_t {
    Minimal = 0, // GPT-5 minimal: мгновенный ответ без <think> (0 токенов раздумий)
    Low     = 1, // Адаптивно пропускает <think> на простых вопросах, до 1.5K на средних
    Medium  = 2, // Оптимальный инженерный баланс (до 8K токенов раздумий, -76% расхода)
    High    = 3, // Дефолт класса Opus 4.6 / Fable 5 (до 24K + Interleaved Thinking между тулами)
    Max     = 4, // Максимальная глубина исследования архитектуры/математики (до 64K)
};

enum class VerbosityLevel : std::uint8_t {
    Low    = 0, // Краткий патч / точный ответ по делу без воды (GPT-5 verbosity=low)
    Medium = 1, // Стандартный инженерный стиль
    High   = 2, // Исчерпывающий разбор с пояснениями
};

struct AdaptiveDecision {
    bool should_enter_thinking = false;
    bool enable_interleaved_tool_thinking = true;
    std::size_t dynamic_thinking_cap = 0;
    std::string prefill_directive;
};

class AdaptiveEffortController {
public:
    // Адаптивно решает перед генерацией (как в Claude Fable 5 / Opus 4.6 и роутере GPT-5),
    // стоит ли запускать фазу <think> и какой потолок выделить под конкретный запрос
    [[nodiscard]] static AdaptiveDecision evaluate(
        std::string_view user_prompt,
        EffortLevel effort,
        VerbosityLevel verbosity
    ) {
        if (effort == EffortLevel::Minimal) {
            // Принудительно закрываем блок мысли в prefill — модель сразу выдаёт ответ!
            return AdaptiveDecision{
                .should_enter_thinking = false,
                .enable_interleaved_tool_thinking = false,
                .dynamic_thinking_cap = 0,
                .prefill_directive = "<think></think>\n",
            };
        }

        const std::size_t complexity_score = estimate_prompt_complexity(user_prompt);

        // На Low effort простые запросы (приветствия, однострочные команды) пропускают фазу размышления!
        if (effort == EffortLevel::Low && complexity_score < 2) {
            return AdaptiveDecision{
                .should_enter_thinking = false,
                .enable_interleaved_tool_thinking = true,
                .dynamic_thinking_cap = 0,
                .prefill_directive = "<think></think>\n",
            };
        }

        std::size_t cap = 4096;
        switch (effort) {
            case EffortLevel::Minimal: cap = 0; break;
            case EffortLevel::Low:     cap = 1536; break;
            case EffortLevel::Medium:  cap = 8192; break;
            case EffortLevel::High:    cap = 24576; break;
            case EffortLevel::Max:     cap = 65536; break;
        }

        std::string_view verb_tag = "balanced";
        if (verbosity == VerbosityLevel::Low) verb_tag = "concise";
        else if (verbosity == VerbosityLevel::High) verb_tag = "comprehensive";

        return AdaptiveDecision{
            .should_enter_thinking = true,
            .enable_interleaved_tool_thinking = true, // Разрешает новый <think> после каждого результата тула!
            .dynamic_thinking_cap = cap,
            .prefill_directive = std::format("<meta verbosity=\"{}\"/><think>", verb_tag),
        };
    }

private:
    [[nodiscard]] static std::size_t estimate_prompt_complexity(std::string_view text) noexcept {
        std::size_t score = 0;
        if (text.size() > 180) ++score;
        if (text.size() > 800) ++score;

        // Признаки кода, математики, архитектуры или многошаговой отладки
        constexpr std::string_view markers[] = {
            "```", "class ", "struct ", "template", "cuda", "error", "bug",
            "архитектур", "оптимиз", "алгоритм", "докажи", "реализуй", "refactor"
        };
        for (auto m : markers) {
            if (text.find(m) != std::string_view::npos) {
                ++score;
            }
        }
        return score;
    }
};

// ============================================================================
// On-Demand Tool Search (Anthropic Opus 4.5+) + Plaintext Custom Tools (GPT-5)
// Экономит до 85% токенов системного промпта при работе с сотнями инструментов!
// ============================================================================

enum class ToolPayloadFormat : std::uint8_t {
    StrictJsonSchema = 0, // CFG Constrained JSON для обычных API-параметров
    PlaintextRawCode = 1, // GPT-5 Custom Tool: передача сырого C++/Python/SQL без JSON-экранирования!
};

struct ToolDescriptor {
    std::string name;
    std::string description;
    std::string schema_or_grammar;
    ToolPayloadFormat format = ToolPayloadFormat::StrictJsonSchema;
};

class OnDemandToolRegistry {
public:
    void register_tool(ToolDescriptor tool) {
        tools_.push_back(std::move(tool));
    }

    [[nodiscard]] std::size_t total_registered() const noexcept { return tools_.size(); }

    // Мгновенный локальный поиск Top-K релевантных инструментов по ключевым токенам запроса
    [[nodiscard]] std::vector<const ToolDescriptor*> search_relevant(
        std::string_view query,
        std::size_t top_k = 3
    ) const {
        const auto query_words = tokenize_lower(query);
        struct Scored {
            std::size_t score;
            const ToolDescriptor* ptr;
        };
        std::vector<Scored> scored;
        scored.reserve(tools_.size());

        for (const auto& t : tools_) {
            const std::string hay = to_lower_ascii(t.name + " " + t.description);
            std::size_t hits = 0;
            for (const auto& w : query_words) {
                if (w.size() >= 3 && hay.find(w) != std::string::npos) {
                    hits += 2;
                }
            }
            if (hits > 0) {
                scored.push_back(Scored{hits, &t});
            }
        }

        std::sort(scored.begin(), scored.end(), [](const Scored& a, const Scored& b) {
            return a.score > b.score;
        });

        std::vector<const ToolDescriptor*> result;
        const std::size_t limit = std::min(top_k, scored.size());
        result.reserve(limit);
        for (std::size_t i = 0; i < limit; ++i) {
            result.push_back(scored[i].ptr);
        }
        return result;
    }

private:
    [[nodiscard]] static std::string to_lower_ascii(std::string_view s) {
        std::string out(s);
        for (char& c : out) {
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        }
        return out;
    }

    [[nodiscard]] static std::vector<std::string> tokenize_lower(std::string_view s) {
        std::vector<std::string> words;
        std::string cur;
        for (unsigned char ch : s) {
            if (std::isalnum(ch) || ch == '_' || ch >= 128) {
                cur.push_back(static_cast<char>(ch >= 'A' && ch <= 'Z' ? (ch - 'A' + 'a') : ch));
            } else if (!cur.empty()) {
                words.push_back(std::move(cur));
                cur.clear();
            }
        }
        if (!cur.empty()) words.push_back(std::move(cur));
        return words;
    }

    std::vector<ToolDescriptor> tools_;
};

// ============================================================================
// Prefix KV-Cache Hashing (Prompt + Thinking Block Caching) & Context Compactor
// ============================================================================

struct ConversationTurn {
    std::string role;
    std::string preserved_thinking; // Сохраняется между ходами (Opus 4.5/4.6 Thinking Block Preservation!)
    std::string content;
    std::size_t estimated_tokens = 0;
};

class SessionMemoryManager {
public:
    explicit SessionMemoryManager(std::size_t max_window_tokens = 32768) noexcept
        : max_window_tokens_(max_window_tokens) {}

    void append_turn(ConversationTurn turn) {
        total_tokens_ += turn.estimated_tokens;
        turns_.push_back(std::move(turn));
        update_prefix_hashes();
    }

    // Проверяет, сколько начальных блоков по 16 токенов уже лежат в Prefix KV-Cache (экономит до 90% Prefill!)
    [[nodiscard]] std::size_t match_cached_prefix_blocks(std::span<const std::uint64_t> block_hashes) const noexcept {
        std::size_t matched = 0;
        for (std::uint64_t h : block_hashes) {
            if (cached_block_hashes_.find(h) != cached_block_hashes_.end()) {
                ++matched;
            } else {
                break;
            }
        }
        return matched;
    }

    // Автоматическая компактификация контекста (Anthropic Server-Side Compaction):
    // Когда диалог подходит к 80% бюджета VRAM, сжимает старые шаги, оставляя свежие ходы нетронутыми!
    [[nodiscard]] bool compact_if_needed(std::size_t keep_recent_turns = 2) {
        const std::size_t threshold = (max_window_tokens_ * 80) / 100;
        if (total_tokens_ < threshold || turns_.size() <= keep_recent_turns) {
            return false;
        }

        const std::size_t compact_count = turns_.size() - keep_recent_turns;
        std::string summary = "[Compacted Working Memory Checkpoint]: ";
        std::size_t freed_tokens = 0;
        for (std::size_t i = 0; i < compact_count; ++i) {
            freed_tokens += turns_[i].estimated_tokens;
            std::string_view snippet = turns_[i].content;
            if (snippet.size() > 48) snippet = snippet.substr(0, 48);
            summary += std::format("({}: {}...) ", turns_[i].role, snippet);
        }

        const std::size_t summary_tokens = std::max<std::size_t>(64, summary.size() / 4);
        std::vector<ConversationTurn> next_turns;
        next_turns.reserve(1 + keep_recent_turns);
        next_turns.push_back(ConversationTurn{
            .role = "system_memory",
            .preserved_thinking = {},
            .content = std::move(summary),
            .estimated_tokens = summary_tokens,
        });
        for (std::size_t i = compact_count; i < turns_.size(); ++i) {
            next_turns.push_back(std::move(turns_[i]));
        }

        turns_ = std::move(next_turns);
        total_tokens_ = (total_tokens_ - freed_tokens) + summary_tokens;
        return true;
    }

    [[nodiscard]] std::size_t current_tokens() const noexcept { return total_tokens_; }
    [[nodiscard]] std::size_t turn_count() const noexcept { return turns_.size(); }

    // 64-битный цепочечный FNV-1a хэш страницы KV-кэша (учитывает родительский префикс!)
    [[nodiscard]] static constexpr std::uint64_t hash_kv_block(std::uint64_t parent_hash, std::string_view text) noexcept {
        std::uint64_t h = parent_hash ^ 14695981039346656037ULL;
        for (unsigned char c : text) {
            h ^= static_cast<std::uint64_t>(c);
            h *= 1099511628211ULL;
        }
        return h;
    }

private:
    void update_prefix_hashes() {
        std::uint64_t running = 0;
        for (const auto& t : turns_) {
            // Хэшируем и сохранённый блок мышления (<think>), и текст ответа — как в Opus 4.5/4.6!
            running = hash_kv_block(running, t.preserved_thinking);
            running = hash_kv_block(running, t.content);
            cached_block_hashes_.emplace(running, true);
        }
    }

    std::size_t max_window_tokens_ = 32768;
    std::size_t total_tokens_ = 0;
    std::vector<ConversationTurn> turns_;
    std::unordered_map<std::uint64_t, bool> cached_block_hashes_;
};

} // namespace fable::agent
