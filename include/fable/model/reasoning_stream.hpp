#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <utility>

namespace fable {

enum class StreamSegmentKind {
    Thinking, // Внутреннее рассуждение модели внутри <think>...</think>
    Answer,   // Чистый финальный ответ пользователю
};

struct StreamChunk {
    StreamSegmentKind kind;
    std::string text;
};

// Потоковый конечный автомат для отделения скрытых рассуждений (<think>...</think>)
// и контроля бюджета токенов размышления (как в frontier-моделях класса Opus / R1 / Qwen3)
class ReasoningStreamParser {
public:
    explicit ReasoningStreamParser(std::size_t max_thinking_tokens = 8192) noexcept
        : max_thinking_tokens_(max_thinking_tokens) {}

    // Принимает очередной декодированный кусочек текста от токенизатора
    [[nodiscard]] StreamChunk push_token_text(std::string_view piece) {
        ++seen_tokens_;
        buffer_.append(piece);

        if (!in_thinking_ && !finished_thinking_) {
            if (buffer_.starts_with(kOpenTag)) {
                in_thinking_ = true;
                buffer_.erase(0, kOpenTag.size());
                return {StreamSegmentKind::Thinking, std::exchange(buffer_, {})};
            }
            // Если текст ещё короткий и может быть префиксом "<think>", придержим буфер
            if (kOpenTag.starts_with(buffer_)) {
                return {StreamSegmentKind::Thinking, ""};
            }
            finished_thinking_ = true;
            return {StreamSegmentKind::Answer, std::exchange(buffer_, {})};
        }

        if (in_thinking_) {
            ++thinking_tokens_used_;
            const auto close_pos = buffer_.find(kCloseTag);
            if (close_pos != std::string::npos) {
                std::string thought_tail = buffer_.substr(0, close_pos);
                std::string answer_head = buffer_.substr(close_pos + kCloseTag.size());
                buffer_.clear();
                in_thinking_ = false;
                finished_thinking_ = true;
                if (!answer_head.empty()) {
                    pending_answer_ = std::move(answer_head);
                }
                return {StreamSegmentKind::Thinking, std::move(thought_tail)};
            }
            // Удерживаем хвост на случай если "</think>" разорвало между двумя токенами
            if (buffer_.size() > kCloseTag.size()) {
                const std::size_t safe_len = buffer_.size() - kCloseTag.size();
                std::string chunk = buffer_.substr(0, safe_len);
                buffer_.erase(0, safe_len);
                return {StreamSegmentKind::Thinking, std::move(chunk)};
            }
            return {StreamSegmentKind::Thinking, ""};
        }

        std::string out = std::exchange(pending_answer_, {});
        out.append(buffer_);
        buffer_.clear();
        return {StreamSegmentKind::Answer, std::move(out)};
    }

    // Сигнал сэмплеру принудительно подавить дальнейшее размышление и вставить "</think>\n",
    // если модель превысила бюджет раздумий
    [[nodiscard]] bool should_force_end_thinking() const noexcept {
        return in_thinking_ && (thinking_tokens_used_ >= max_thinking_tokens_);
    }

    [[nodiscard]] std::size_t thinking_tokens_used() const noexcept { return thinking_tokens_used_; }

private:
    static constexpr std::string_view kOpenTag = "<think>";
    static constexpr std::string_view kCloseTag = "</think>";

    std::size_t max_thinking_tokens_ = 8192;
    std::size_t seen_tokens_ = 0;
    std::size_t thinking_tokens_used_ = 0;
    bool in_thinking_ = false;
    bool finished_thinking_ = false;
    std::string buffer_;
    std::string pending_answer_;
};

} // namespace fable
