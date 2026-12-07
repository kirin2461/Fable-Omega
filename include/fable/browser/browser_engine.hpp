#pragma once

#include "fable/core/status.hpp"
#include "fable/symbolic/soar_clips_core.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace fable::browser {

// Интерактивный или семантический узел Accessibility-дерева с короткой ссылкой @e1, @e2...
// (архитектура сжатых снапшотов agent-browser / Lightpanda: экономия >93% токенов и KV-кэша!)
struct AxElementRef {
    std::string ref_id;       // например "@e1"
    std::string role;         // "button", "link", "textbox", "heading", "checkbox"
    std::string name;         // видимая метка / aria-label / placeholder
    std::string value;        // текущее значение поля ввода
    std::string href;         // целевой URL (для ссылок)
    std::int64_t backend_node_id = 0; // ID узла для живого Chrome DevTools Protocol (CDP)
    bool interactive = true;
};

struct BrowserSnapshot {
    std::string current_url;
    std::string title;
    std::vector<AxElementRef> elements;
    std::vector<std::string> console_errors;
    std::vector<std::string> network_failures;
    std::size_t raw_html_bytes = 0;
    std::size_t compact_snapshot_bytes = 0;
    std::size_t stripped_hidden_injection_nodes = 0;

    // Компактная текстовая сериализация для инжекции прямо в KV-кэш LLM (<browser_state>...</browser_state>)
    [[nodiscard]] std::string to_compact_prompt_block(bool interactive_only = true) const;
};

struct BrowserCommand {
    std::string op;      // "open", "snapshot", "click", "fill", "eval_js", "console"
    std::string target;  // URL, "@e1", или JS-выражение
    std::string value;   // текст для "fill"
    bool interactive_only = true;
};

// Нативный браузерный движок C++23, вшитый напрямую в Fable-Omega:
//  1) Управляет внешним Chromium/Brave/Lightpanda по сырому Chrome DevTools Protocol (CDP WebSocket RFC 6455)
//     с флагом --disable-gpu (0 MiB расхода VRAM на видеокарте RTX 5050!).
//  2) Содержит встроенный автономный парсер HTML5 -> Pruned Accessibility Tree (@e1..@eN) с вырезанием
//     скрытых DOM Prompt-Injection узлов (display:none, visibility:hidden, aria-hidden="true").
//  3) Проверяет каждый URL и действие через нейро-символьный щит SOAR+CLIPS (защита от file:// SSRF и javascript: XSS).
class NativeBrowserEngine {
public:
    NativeBrowserEngine() = default;

    // Подключение к живому браузеру по Chrome DevTools Protocol (например 127.0.0.1:9222)
    [[nodiscard]] Status attach_cdp_endpoint(std::string host = "127.0.0.1", std::uint16_t port = 9222);

    // Загрузка HTML напрямую в встроенное ядро (для мгновенной работы без внешнего процесса и тестов)
    void load_html_document(
        std::string url,
        std::string_view raw_html,
        std::vector<std::string> console_errs = {},
        std::vector<std::string> net_errs = {}
    );

    // Разбор JSON/DSL команды вида <browser_call>{"op":"click","target":"@e2"}</browser_call>
    [[nodiscard]] static Result<BrowserCommand> parse_browser_call(std::string_view raw_call);

    // Исполнение команды с формальной верификацией безопасности в SOAR+CLIPS
    [[nodiscard]] Result<std::string> execute_verified(
        const BrowserCommand& cmd,
        symbolic::ClipsReteLtmsEngine* clips_guard = nullptr
    );

    // Извлечение первого завершённого блока <browser_call>...</browser_call> из буфера ответа LLM
    [[nodiscard]] static bool extract_pending_call_tag(
        std::string_view text,
        std::size_t search_from,
        std::size_t& out_tag_start,
        std::size_t& out_tag_end,
        std::string& out_inner_payload
    );

    [[nodiscard]] const BrowserSnapshot& current_snapshot() const noexcept { return snapshot_; }
    [[nodiscard]] bool cdp_connected() const noexcept { return cdp_connected_; }

private:
    [[nodiscard]] Status verify_url_safety(
        std::string_view url,
        symbolic::ClipsReteLtmsEngine* clips_guard
    ) const;

    [[nodiscard]] Result<std::string> cdp_http_get(std::string_view path) const;
    [[nodiscard]] Result<std::string> cdp_send_json_rpc(std::string_view method, std::string_view params_json);

    void rebuild_ax_tree_from_html(std::string_view html);

    std::string cdp_host_ = "127.0.0.1";
    std::uint16_t cdp_port_ = 9222;
    std::string cdp_ws_path_;
    bool cdp_connected_ = false;
    std::uint64_t next_rpc_id_ = 1;

    BrowserSnapshot snapshot_{};
    std::unordered_map<std::string, std::size_t> ref_index_;
    std::unordered_map<std::string, std::string> virtual_pages_;
};

} // namespace fable::browser
