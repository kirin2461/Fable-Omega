#include "fable/tokenizer/bpe_tokenizer.hpp"

#include <algorithm>
#include <charconv>
#include <fstream>
#include <limits>
#include <sstream>

namespace fable {

namespace {

// Кодирование одной Unicode кодовой точки (U+0000 .. U+10FFFF) в UTF-8 строку
[[nodiscard]] std::string codepoint_to_utf8(std::uint32_t cp) {
    std::string out;
    if (cp <= 0x7FU) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFU) {
        out.push_back(static_cast<char>(0xC0U | ((cp >> 6U) & 0x1FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else if (cp <= 0xFFFFU) {
        out.push_back(static_cast<char>(0xE0U | ((cp >> 12U) & 0x0FU)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else {
        out.push_back(static_cast<char>(0xF0U | ((cp >> 18U) & 0x07U)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 12U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    }
    return out;
}

// Экранирование UTF-8 строки для записи в JSON
[[nodiscard]] std::string escape_json_string(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20U) {
                    static constexpr char kHex[] = "0123456789abcdef";
                    out += "\\u00";
                    out.push_back(kHex[(c >> 4U) & 0x0FU]);
                    out.push_back(kHex[c & 0x0FU]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

void skip_ws(std::string_view s, std::size_t& pos) noexcept {
    while (pos < s.size()) {
        const char c = s[pos];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            ++pos;
        } else {
            break;
        }
    }
}

[[nodiscard]] Result<std::string> parse_json_str(std::string_view s, std::size_t& pos) {
    skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != '"') {
        return make_error(ErrorCode::ParseError, "Expected JSON string at offset {}", pos);
    }
    ++pos;
    std::string out;
    while (pos < s.size()) {
        const char c = s[pos++];
        if (c == '"') {
            return out;
        }
        if (c == '\\') {
            if (pos >= s.size()) {
                return make_error(ErrorCode::ParseError, "Trailing escape in JSON string");
            }
            const char esc = s[pos++];
            switch (esc) {
                case '"':  out.push_back('"');  break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    if (pos + 4 > s.size()) {
                        return make_error(ErrorCode::ParseError, "Incomplete \\uXXXX escape");
                    }
                    std::uint32_t cp = 0;
                    auto [ptr, ec] = std::from_chars(s.data() + pos, s.data() + pos + 4, cp, 16);
                    if (ec != std::errc{} || ptr != s.data() + pos + 4) {
                        return make_error(ErrorCode::ParseError, "Invalid hex in \\uXXXX");
                    }
                    pos += 4;
                    out += codepoint_to_utf8(cp);
                    break;
                }
                default:
                    out.push_back(esc);
                    break;
            }
        } else {
            out.push_back(c);
        }
    }
    return make_error(ErrorCode::ParseError, "Unterminated JSON string");
}

[[nodiscard]] Result<std::uint32_t> parse_json_u32(std::string_view s, std::size_t& pos) {
    skip_ws(s, pos);
    std::uint32_t val = 0;
    auto [ptr, ec] = std::from_chars(s.data() + pos, s.data() + s.size(), val);
    if (ec != std::errc{}) {
        return make_error(ErrorCode::ParseError, "Expected uint32 at offset {}", pos);
    }
    pos = static_cast<std::size_t>(ptr - s.data());
    return val;
}

// Пропуск произвольного JSON-значения (объекта, массива, строки, числа, bool/null)
Status skip_json_value(std::string_view s, std::size_t& pos) {
    skip_ws(s, pos);
    if (pos >= s.size()) return make_error(ErrorCode::ParseError, "Unexpected EOF in JSON");
    const char c = s[pos];
    if (c == '"') {
        auto r = parse_json_str(s, pos);
        if (!r) return std::unexpected(r.error());
        return {};
    }
    if (c == '{' || c == '[') {
        const char open_c = c;
        const char close_c = (c == '{') ? '}' : ']';
        int depth = 0;
        while (pos < s.size()) {
            skip_ws(s, pos);
            if (pos >= s.size()) break;
            if (s[pos] == '"') {
                auto r = parse_json_str(s, pos);
                if (!r) return std::unexpected(r.error());
                continue;
            }
            if (s[pos] == open_c) {
                ++depth;
                ++pos;
            } else if (s[pos] == close_c) {
                ++pos;
                if (--depth == 0) return {};
            } else {
                ++pos;
            }
        }
        return make_error(ErrorCode::ParseError, "Unbalanced '{}' in JSON", open_c);
    }
    while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' &&
           s[pos] != ' ' && s[pos] != '\n' && s[pos] != '\r' && s[pos] != '\t') {
        ++pos;
    }
    return {};
}

// Поиск ключа на верхнем уровне конкретного JSON-объекта (начиная с '{')
[[nodiscard]] std::optional<std::size_t> find_key_in_object(
    std::string_view json,
    std::size_t obj_start,
    std::string_view target_key
) {
    std::size_t pos = obj_start;
    skip_ws(json, pos);
    if (pos >= json.size() || json[pos] != '{') return std::nullopt;
    ++pos;

    while (pos < json.size()) {
        skip_ws(json, pos);
        if (pos < json.size() && json[pos] == '}') return std::nullopt;
        auto key_res = parse_json_str(json, pos);
        if (!key_res) return std::nullopt;
        skip_ws(json, pos);
        if (pos >= json.size() || json[pos] != ':') return std::nullopt;
        ++pos;
        skip_ws(json, pos);
        if (*key_res == target_key) {
            return pos;
        }
        if (!skip_json_value(json, pos)) return std::nullopt;
        skip_ws(json, pos);
        if (pos < json.size() && json[pos] == ',') ++pos;
    }
    return std::nullopt;
}

} // namespace

BpeTokenizer::BpeTokenizer() {
    init_gpt2_byte_tables();
}

void BpeTokenizer::init_gpt2_byte_tables() {
    byte_to_unicode_.resize(256);
    unicode_to_byte_.clear();

    auto is_direct_gpt2_byte = [](std::uint32_t b) constexpr noexcept -> bool {
        return (b >= 33U && b <= 126U) ||
               (b >= 161U && b <= 172U) ||
               (b >= 174U && b <= 255U);
    };

    std::uint32_t extra_offset = 0;
    for (std::uint32_t b = 0; b < 256U; ++b) {
        const std::uint32_t cp = is_direct_gpt2_byte(b) ? b : (256U + extra_offset++);
        std::string u8 = codepoint_to_utf8(cp);
        byte_to_unicode_[b] = u8;
        unicode_to_byte_.emplace(std::move(u8), static_cast<std::uint8_t>(b));
    }
}

void BpeTokenizer::refresh_special_ids() {
    auto lookup_or = [this](std::string_view tok, std::uint32_t fallback) -> std::uint32_t {
        auto it = token_to_id_.find(std::string(tok));
        return (it != token_to_id_.end()) ? it->second : fallback;
    };

    special_.bos_id         = lookup_or("<|bos|>", lookup_or("<|endoftext|>", 0U));
    special_.eos_id         = lookup_or("<|endoftext|>", lookup_or("<|im_end|>", 1U));
    special_.im_start_id    = lookup_or("<|im_start|>", 2U);
    special_.im_end_id      = lookup_or("<|im_end|>", 3U);
    special_.think_open_id  = lookup_or("<think>", 4U);
    special_.think_close_id = lookup_or("</think>", 5U);

    std::sort(
        special_tokens_.begin(),
        special_tokens_.end(),
        [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); }
    );
}

BpeTokenizer BpeTokenizer::build_fable_omega_default() {
    BpeTokenizer tok;

    // 1. Спецтокены управления и размышления (ID 0..5)
    const std::vector<std::string> specials = {
        "<|bos|>",
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
    };
    for (const auto& sp : specials) {
        const auto id = static_cast<std::uint32_t>(tok.id_to_token_.size());
        tok.id_to_token_.push_back(sp);
        tok.token_to_id_.emplace(sp, id);
        tok.special_tokens_.emplace_back(sp, id);
    }

    // 2. Все 256 обратимых байтов GPT-2 (ID 6..261) — гарантия 100% покрытия UTF-8 (включая кириллицу!)
    for (std::uint32_t b = 0; b < 256U; ++b) {
        const std::string& piece = tok.byte_to_unicode_[b];
        const auto id = static_cast<std::uint32_t>(tok.id_to_token_.size());
        tok.id_to_token_.push_back(piece);
        tok.token_to_id_.emplace(piece, id);
    }

    // 3. Вспомогательная процедура: учим BPE-слияния для частых слов C++23, CUDA и рассуждений,
    // чтобы длинные конструкции кодировались цельными макро-токенами!
    auto teach_phrase_as_bpe_chain = [&tok](std::string_view utf8_word) {
        std::vector<std::string> syms;
        syms.reserve(utf8_word.size());
        for (unsigned char b : utf8_word) {
            syms.push_back(tok.byte_to_unicode_[b]);
        }
        while (syms.size() >= 2) {
            std::pair<std::string, std::string> pair{syms[0], syms[1]};
            std::string merged = pair.first + pair.second;
            if (!tok.token_to_id_.contains(merged)) {
                const auto id = static_cast<std::uint32_t>(tok.id_to_token_.size());
                tok.id_to_token_.push_back(merged);
                tok.token_to_id_.emplace(merged, id);
                tok.merge_ranks_.emplace(pair, tok.merge_list_.size());
                tok.merge_list_.push_back(std::move(pair));
            }
            syms.erase(syms.begin());
            syms[0] = std::move(merged);
        }
    };

    const std::vector<std::string_view> core_lexicon = {
        "system\n", "user\n", "assistant\n",
        "std::make_unique", "std::move", "DeviceBuffer", "cudaMallocAsync",
        "*raw_ptr", "safe_ptr.get()", "nullptr", "return ", "constexpr ",
        "Анализ:", "Проверка", "SOAR", "CLIPS", "безопасно", "ошибка",
        " владение", " перемещено", " используем ", " указатель", " память",
        " RTX 5050", " MXFP4", " Fable-Omega", " G*", "\n```cpp\n", "\n```\n"
    };
    for (std::string_view w : core_lexicon) {
        teach_phrase_as_bpe_chain(w);
    }

    // Добиваем размер словаря до кратности 32 (384 токена) для идеального выравнивания под блоки MXFP4 (32 эл.)!
    while (tok.id_to_token_.size() % 32ULL != 0ULL || tok.id_to_token_.size() < 384ULL) {
        const auto id = static_cast<std::uint32_t>(tok.id_to_token_.size());
        std::string reserved = "<|reserved_" + std::to_string(id) + "|>";
        tok.id_to_token_.push_back(reserved);
        tok.token_to_id_.emplace(std::move(reserved), id);
    }

    tok.refresh_special_ids();
    return tok;
}

Status BpeTokenizer::save_to_json_file(const std::filesystem::path& path) const {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
        return make_error(ErrorCode::IoError, "Cannot open '{}' for writing tokenizer.json", path.string());
    }

    ofs << "{\n  \"version\": \"1.0\",\n  \"added_tokens\": [\n";
    for (std::size_t i = 0; i < special_tokens_.size(); ++i) {
        const auto& [content, id] = special_tokens_[i];
        ofs << "    {\"id\": " << id << ", \"content\": \"" << escape_json_string(content) << "\", \"special\": true}"
            << (i + 1 < special_tokens_.size() ? "," : "") << "\n";
    }
    ofs << "  ],\n  \"model\": {\n    \"type\": \"BPE\",\n    \"vocab\": {\n";
    for (std::size_t id = 0; id < id_to_token_.size(); ++id) {
        ofs << "      \"" << escape_json_string(id_to_token_[id]) << "\": " << id
            << (id + 1 < id_to_token_.size() ? "," : "") << "\n";
    }
    ofs << "    },\n    \"merges\": [\n";
    for (std::size_t i = 0; i < merge_list_.size(); ++i) {
        ofs << "      [\"" << escape_json_string(merge_list_[i].first) << "\", \""
            << escape_json_string(merge_list_[i].second) << "\"]"
            << (i + 1 < merge_list_.size() ? "," : "") << "\n";
    }
    ofs << "    ]\n  }\n}\n";
    return {};
}

Result<BpeTokenizer> BpeTokenizer::from_json_file(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return make_error(ErrorCode::IoError, "Failed to open tokenizer file '{}'", path.string());
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    const std::string json = ss.str();

    BpeTokenizer tok;

    // 1. Находим объект "model" (или читаем корень, если это плоский словарь)
    const std::size_t model_pos = find_key_in_object(json, 0, "model").value_or(0ULL);
    const auto vocab_pos_opt = find_key_in_object(json, model_pos, "vocab");
    if (!vocab_pos_opt) {
        return make_error(ErrorCode::ParseError, "Missing 'model.vocab' in '{}'", path.string());
    }

    std::size_t pos = *vocab_pos_opt;
    skip_ws(json, pos);
    if (pos >= json.size() || json[pos] != '{') {
        return make_error(ErrorCode::ParseError, "'vocab' must be a JSON object");
    }
    ++pos;

    std::uint32_t max_id = 0;
    std::vector<std::pair<std::string, std::uint32_t>> entries;
    while (pos < json.size()) {
        skip_ws(json, pos);
        if (pos < json.size() && json[pos] == '}') {
            ++pos;
            break;
        }
        auto piece_res = parse_json_str(json, pos);
        if (!piece_res) return std::unexpected(piece_res.error());
        skip_ws(json, pos);
        if (pos >= json.size() || json[pos] != ':') {
            return make_error(ErrorCode::ParseError, "Expected ':' in vocab entry");
        }
        ++pos;
        auto id_res = parse_json_u32(json, pos);
        if (!id_res) return std::unexpected(id_res.error());
        max_id = std::max(max_id, *id_res);
        entries.emplace_back(std::move(*piece_res), *id_res);

        skip_ws(json, pos);
        if (pos < json.size() && json[pos] == ',') ++pos;
    }

    // 2. Читаем "added_tokens" (если есть на верхнем уровне)
    if (const auto added_opt = find_key_in_object(json, 0, "added_tokens"); added_opt.has_value()) {
        std::size_t apos = *added_opt;
        skip_ws(json, apos);
        if (apos < json.size() && json[apos] == '[') {
            ++apos;
            while (apos < json.size()) {
                skip_ws(json, apos);
                if (apos < json.size() && json[apos] == ']') break;
                if (json[apos] == '{') {
                    const std::size_t obj_pos = apos;
                    auto id_field = find_key_in_object(json, obj_pos, "id");
                    auto content_field = find_key_in_object(json, obj_pos, "content");
                    if (id_field && content_field) {
                        std::size_t ip = *id_field;
                        std::size_t cp = *content_field;
                        auto tid = parse_json_u32(json, ip);
                        auto tstr = parse_json_str(json, cp);
                        if (tid && tstr) {
                            max_id = std::max(max_id, *tid);
                            entries.emplace_back(*tstr, *tid);
                            tok.special_tokens_.emplace_back(std::move(*tstr), *tid);
                        }
                    }
                    if (!skip_json_value(json, apos)) break;
                } else {
                    break;
                }
                skip_ws(json, apos);
                if (apos < json.size() && json[apos] == ',') ++apos;
            }
        }
    }

    tok.id_to_token_.assign(static_cast<std::size_t>(max_id) + 1ULL, "");
    for (auto& [piece, id] : entries) {
        tok.id_to_token_[id] = piece;
        tok.token_to_id_[piece] = id;
    }

    // 3. Читаем "merges" (поддерживаются оба стандарта HF: ["a b", ...] и [["a", "b"], ...])
    if (const auto merges_opt = find_key_in_object(json, model_pos, "merges"); merges_opt.has_value()) {
        std::size_t mpos = *merges_opt;
        skip_ws(json, mpos);
        if (mpos < json.size() && json[mpos] == '[') {
            ++mpos;
            while (mpos < json.size()) {
                skip_ws(json, mpos);
                if (mpos < json.size() && json[mpos] == ']') break;

                std::string left;
                std::string right;
                if (json[mpos] == '[') {
                    ++mpos;
                    auto l_res = parse_json_str(json, mpos);
                    if (!l_res) return std::unexpected(l_res.error());
                    skip_ws(json, mpos);
                    if (mpos < json.size() && json[mpos] == ',') ++mpos;
                    auto r_res = parse_json_str(json, mpos);
                    if (!r_res) return std::unexpected(r_res.error());
                    skip_ws(json, mpos);
                    if (mpos < json.size() && json[mpos] == ']') ++mpos;
                    left = std::move(*l_res);
                    right = std::move(*r_res);
                } else {
                    auto line_res = parse_json_str(json, mpos);
                    if (!line_res) return std::unexpected(line_res.error());
                    const std::size_t sp = line_res->find(' ');
                    if (sp != std::string::npos) {
                        left = line_res->substr(0, sp);
                        right = line_res->substr(sp + 1);
                    }
                }

                if (!left.empty() && !right.empty()) {
                    std::pair<std::string, std::string> p{std::move(left), std::move(right)};
                    tok.merge_ranks_.emplace(p, tok.merge_list_.size());
                    tok.merge_list_.push_back(std::move(p));
                }

                skip_ws(json, mpos);
                if (mpos < json.size() && json[mpos] == ',') ++mpos;
            }
        }
    }

    tok.refresh_special_ids();
    return tok;
}

std::vector<std::uint32_t> BpeTokenizer::encode_ordinary_span(std::string_view span_bytes) const {
    if (span_bytes.empty()) return {};

    // Разбиваем вход на предтокены (слова/пробельные группы), как в GPT-2 / Qwen pre-tokenizer,
    // чтобы BPE-слияния не склеивали несвязанные слова через переносы строк.
    std::vector<std::uint32_t> out_ids;
    std::size_t cursor = 0;
    while (cursor < span_bytes.size()) {
        std::size_t chunk_end = cursor + 1;
        // Ограничиваем длину одного BPE-окна разумным куском (до пробела или 64 байт)
        if (span_bytes[cursor] != '\n') {
            while (chunk_end < span_bytes.size() &&
                   (chunk_end - cursor) < 48ULL &&
                   span_bytes[chunk_end] != '\n') {
                if (span_bytes[chunk_end] == ' ' && (chunk_end > cursor + 1)) {
                    break;
                }
                ++chunk_end;
            }
        }

        std::vector<std::string> word;
        word.reserve(chunk_end - cursor);
        for (std::size_t i = cursor; i < chunk_end; ++i) {
            const auto b = static_cast<std::uint8_t>(span_bytes[i]);
            word.push_back(byte_to_unicode_[b]);
        }
        cursor = chunk_end;

        // Классический цикл жадных слияний BPE по минимальному рангу в merge_ranks_
        while (word.size() >= 2ULL && !merge_ranks_.empty()) {
            std::size_t best_rank = std::numeric_limits<std::size_t>::max();
            std::size_t best_idx = 0;
            for (std::size_t i = 0; i + 1 < word.size(); ++i) {
                auto it = merge_ranks_.find({word[i], word[i + 1]});
                if (it != merge_ranks_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = i;
                }
            }
            if (best_rank == std::numeric_limits<std::size_t>::max()) {
                break;
            }
            word[best_idx] += word[best_idx + 1];
            word.erase(word.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
        }

        for (const auto& piece : word) {
            auto it = token_to_id_.find(piece);
            if (it != token_to_id_.end()) {
                out_ids.push_back(it->second);
            } else {
                // Посимвольный байтовый откат (если загрузили внешний неполный словарь)
                for (unsigned char raw_c : piece) {
                    auto bit = token_to_id_.find(byte_to_unicode_[raw_c]);
                    if (bit != token_to_id_.end()) out_ids.push_back(bit->second);
                }
            }
        }
    }
    return out_ids;
}

std::vector<std::uint32_t> BpeTokenizer::encode(std::string_view text) const {
    std::vector<std::uint32_t> result;
    std::size_t pos = 0;

    while (pos < text.size()) {
        std::size_t next_sp_pos = std::string_view::npos;
        std::size_t matched_idx = 0;

        for (std::size_t s = 0; s < special_tokens_.size(); ++s) {
            const std::size_t found = text.find(special_tokens_[s].first, pos);
            if (found != std::string_view::npos) {
                if (next_sp_pos == std::string_view::npos || found < next_sp_pos) {
                    next_sp_pos = found;
                    matched_idx = s;
                }
            }
        }

        if (next_sp_pos == std::string_view::npos) {
            auto tail = encode_ordinary_span(text.substr(pos));
            result.insert(result.end(), tail.begin(), tail.end());
            break;
        }

        if (next_sp_pos > pos) {
            auto prefix = encode_ordinary_span(text.substr(pos, next_sp_pos - pos));
            result.insert(result.end(), prefix.begin(), prefix.end());
        }

        result.push_back(special_tokens_[matched_idx].second);
        pos = next_sp_pos + special_tokens_[matched_idx].first.size();
    }

    return result;
}

std::string BpeTokenizer::decode_token(std::uint32_t token_id, bool skip_control_tokens) const {
    if (token_id >= id_to_token_.size()) return "";
    const std::string& raw = id_to_token_[token_id];

    // Проверяем, является ли токен спецтокеном (<think> и </think> НЕ скрываем при skip_control_tokens=false,
    // чтобы ReasoningStreamParser мог отделять поток мыслей от чистого ответа!)
    for (const auto& [sp_str, sp_id] : special_tokens_) {
        if (sp_id == token_id) {
            if (skip_control_tokens && token_id != special_.think_open_id && token_id != special_.think_close_id) {
                return "";
            }
            return sp_str;
        }
    }
    if (raw.starts_with("<|reserved_")) {
        return "";
    }

    // Декодируем последовательность UTF-8 символов GPT-2 обратно в исходные байты!
    std::string decoded_bytes;
    decoded_bytes.reserve(raw.size());
    std::size_t i = 0;
    while (i < raw.size()) {
        const auto lead = static_cast<unsigned char>(raw[i]);
        std::size_t char_len = 1;
        if      ((lead & 0x80U) == 0x00U) char_len = 1;
        else if ((lead & 0xE0U) == 0xC0U) char_len = 2;
        else if ((lead & 0xF0U) == 0xE0U) char_len = 3;
        else if ((lead & 0xF8U) == 0xF0U) char_len = 4;

        if (i + char_len > raw.size()) break;
        std::string u8_char = raw.substr(i, char_len);
        auto it = unicode_to_byte_.find(u8_char);
        if (it != unicode_to_byte_.end()) {
            decoded_bytes.push_back(static_cast<char>(it->second));
        } else {
            decoded_bytes += u8_char;
        }
        i += char_len;
    }
    return decoded_bytes;
}

std::string BpeTokenizer::decode(std::span<const std::uint32_t> ids, bool skip_control_tokens) const {
    std::string out;
    for (std::uint32_t id : ids) {
        out += decode_token(id, skip_control_tokens);
    }
    return out;
}

std::optional<std::uint32_t> BpeTokenizer::token_to_id(std::string_view raw_piece) const {
    auto it = token_to_id_.find(std::string(raw_piece));
    if (it != token_to_id_.end()) return it->second;
    const auto ids = encode(raw_piece);
    if (ids.size() == 1ULL) return ids[0];
    return std::nullopt;
}

std::string BpeTokenizer::format_chat_prompt(
    std::string_view system_prompt,
    std::string_view user_prompt,
    bool force_open_think
) const {
    std::string chat = "<|im_start|>system\n";
    chat += system_prompt;
    chat += "<|im_end|>\n<|im_start|>user\n";
    chat += user_prompt;
    chat += "<|im_end|>\n<|im_start|>assistant\n";
    if (force_open_think) {
        chat += "<think>";
    }
    return chat;
}

} // namespace fable
