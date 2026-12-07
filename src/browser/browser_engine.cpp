#include "fable/browser/browser_engine.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <sstream>

#if defined(_WIN32)
#  include <winsock2.h>
#  include <ws2tcpip.h>
#  pragma comment(lib, "ws2_32.lib")
#else
#  include <arpa/inet.h>
#  include <netdb.h>
#  include <sys/socket.h>
#  include <unistd.h>
#endif

namespace fable::browser {

namespace {

[[nodiscard]] std::string to_lower_ascii(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

[[nodiscard]] std::string collapse_ws(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    bool in_ws = false;
    for (char c : s) {
        if (std::isspace(static_cast<unsigned char>(c))) {
            if (!in_ws && !out.empty()) {
                out.push_back(' ');
                in_ws = true;
            }
        } else {
            out.push_back(c);
            in_ws = false;
        }
    }
    if (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

[[nodiscard]] std::string strip_inner_tags(std::string_view html_fragment) {
    std::string out;
    out.reserve(html_fragment.size());
    bool in_tag = false;
    for (char c : html_fragment) {
        if (c == '<') in_tag = true;
        else if (c == '>') in_tag = false;
        else if (!in_tag) out.push_back(c);
    }
    return collapse_ws(out);
}

[[nodiscard]] std::string extract_attr(std::string_view open_tag, std::string_view attr_name) {
    const std::string low_tag = to_lower_ascii(open_tag);
    const std::string needle = to_lower_ascii(attr_name) + "=";
    std::size_t pos = low_tag.find(needle);
    if (pos == std::string::npos) return {};
    pos += needle.size();
    while (pos < open_tag.size() && std::isspace(static_cast<unsigned char>(open_tag[pos]))) ++pos;
    if (pos >= open_tag.size()) return {};

    const char quote = open_tag[pos];
    if (quote == '"' || quote == '\'') {
        ++pos;
        const std::size_t end = open_tag.find(quote, pos);
        if (end == std::string::npos) return {};
        return std::string(open_tag.substr(pos, end - pos));
    }
    std::size_t end = pos;
    while (end < open_tag.size() && !std::isspace(static_cast<unsigned char>(open_tag[end])) && open_tag[end] != '>') {
        ++end;
    }
    return std::string(open_tag.substr(pos, end - pos));
}

// Защита от DOM Prompt Injection: распознаём скрытые узлы (display:none, visibility:hidden, aria-hidden="true", opacity:0)
[[nodiscard]] bool is_hidden_or_adversarial_tag(std::string_view open_tag) {
    const std::string low = to_lower_ascii(open_tag);
    if (low.find("aria-hidden=\"true\"") != std::string::npos ||
        low.find("aria-hidden='true'") != std::string::npos) {
        return true;
    }
    if (low.find(" hidden") != std::string::npos || low.find("\thidden") != std::string::npos) {
        return true;
    }
    const std::string style = to_lower_ascii(extract_attr(open_tag, "style"));
    if (!style.empty()) {
        std::string compact_style;
        for (char c : style) {
            if (!std::isspace(static_cast<unsigned char>(c))) compact_style.push_back(c);
        }
        if (compact_style.find("display:none") != std::string::npos ||
            compact_style.find("visibility:hidden") != std::string::npos ||
            compact_style.find("opacity:0") != std::string::npos ||
            compact_style.find("font-size:0") != std::string::npos) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] std::string extract_json_field(std::string_view json, std::string_view key) {
    const std::string pat = "\"" + std::string(key) + "\"";
    std::size_t p = json.find(pat);
    if (p == std::string::npos) return {};
    p = json.find(':', p + pat.size());
    if (p == std::string::npos) return {};
    ++p;
    while (p < json.size() && std::isspace(static_cast<unsigned char>(json[p]))) ++p;
    if (p >= json.size()) return {};

    if (json[p] == '"') {
        ++p;
        std::string out;
        while (p < json.size()) {
            if (json[p] == '\\' && p + 1 < json.size()) {
                out.push_back(json[p + 1]);
                p += 2;
            } else if (json[p] == '"') {
                break;
            } else {
                out.push_back(json[p++]);
            }
        }
        return out;
    }
    std::size_t end = p;
    while (end < json.size() && json[end] != ',' && json[end] != '}' && !std::isspace(static_cast<unsigned char>(json[end]))) {
        ++end;
    }
    return std::string(json.substr(p, end - p));
}

void close_native_socket(int fd) noexcept {
#if defined(_WIN32)
    closesocket(fd);
#else
    ::close(fd);
#endif
}

[[nodiscard]] int open_tcp_socket(const std::string& host, std::uint16_t port) {
#if defined(_WIN32)
    static bool wsa_init = false;
    if (!wsa_init) {
        WSADATA wsa{};
        (void)WSAStartup(MAKEWORD(2, 2), &wsa);
        wsa_init = true;
    }
#endif
    int fd = static_cast<int>(::socket(AF_INET, SOCK_STREAM, 0));
    if (fd < 0) return -1;

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) <= 0) {
        close_native_socket(fd);
        return -1;
    }
    if (::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) < 0) {
        close_native_socket(fd);
        return -1;
    }
    return fd;
}

} // namespace

std::string BrowserSnapshot::to_compact_prompt_block(bool interactive_only) const {
    std::ostringstream oss;
    oss << "<browser_state url=\"" << current_url << "\" title=\"" << title << "\">\n";
    for (const auto& el : elements) {
        if (interactive_only && !el.interactive) continue;
        oss << "  [" << el.ref_id << "] " << el.role;
        if (!el.name.empty()) oss << " \"" << el.name << "\"";
        if (!el.value.empty()) oss << " value=\"" << el.value << "\"";
        if (!el.href.empty()) oss << " -> " << el.href;
        oss << "\n";
    }
    for (const auto& ce : console_errors) {
        oss << "  [console.error] " << ce << "\n";
    }
    for (const auto& ne : network_failures) {
        oss << "  [network.fail] " << ne << "\n";
    }
    oss << "</browser_state>";
    return oss.str();
}

void NativeBrowserEngine::load_html_document(
    std::string url,
    std::string_view raw_html,
    std::vector<std::string> console_errs,
    std::vector<std::string> net_errs
) {
    // Сначала материализуем независимую копию на случай, если raw_html указывает внутрь virtual_pages_[url]!
    std::string owned_html(raw_html);
    virtual_pages_[url] = owned_html;
    snapshot_ = BrowserSnapshot{};
    snapshot_.current_url = std::move(url);
    snapshot_.raw_html_bytes = owned_html.size();
    snapshot_.console_errors = std::move(console_errs);
    snapshot_.network_failures = std::move(net_errs);
    rebuild_ax_tree_from_html(owned_html);
    snapshot_.compact_snapshot_bytes = snapshot_.to_compact_prompt_block(true).size();
}

void NativeBrowserEngine::rebuild_ax_tree_from_html(std::string_view html) {
    snapshot_.elements.clear();
    ref_index_.clear();

    // Сначала удаляем <script>...</script> и <style>...</style> и извлекаем <title>
    std::string cleaned;
    cleaned.reserve(html.size());
    const std::string low_html = to_lower_ascii(html);

    {
        const std::size_t t_open = low_html.find("<title>");
        const std::size_t t_close = low_html.find("</title>");
        if (t_open != std::string::npos && t_close != std::string::npos && t_close > t_open + 7) {
            snapshot_.title = collapse_ws(html.substr(t_open + 7, t_close - (t_open + 7)));
        }
    }

    std::size_t cursor = 0;
    while (cursor < html.size()) {
        if (low_html.compare(cursor, 7, "<script") == 0) {
            const std::size_t end_s = low_html.find("</script>", cursor);
            cursor = (end_s == std::string::npos) ? html.size() : end_s + 9;
            continue;
        }
        if (low_html.compare(cursor, 6, "<style") == 0) {
            const std::size_t end_st = low_html.find("</style>", cursor);
            cursor = (end_st == std::string::npos) ? html.size() : end_st + 8;
            continue;
        }
        cleaned.push_back(html[cursor++]);
    }

    const std::string low_clean = to_lower_ascii(cleaned);
    std::size_t pos = 0;
    std::size_t next_ref_num = 1;

    while (pos < cleaned.size()) {
        const std::size_t lt = cleaned.find('<', pos);
        if (lt == std::string::npos) break;
        const std::size_t gt = cleaned.find('>', lt + 1);
        if (gt == std::string::npos) break;

        const std::string_view tag_body(cleaned.data() + lt + 1, gt - lt - 1);
        pos = gt + 1;
        if (tag_body.empty() || tag_body[0] == '/' || tag_body[0] == '!') continue;

        // Имя тега
        std::size_t name_end = 0;
        while (name_end < tag_body.size() &&
               !std::isspace(static_cast<unsigned char>(tag_body[name_end])) &&
               tag_body[name_end] != '/') {
            ++name_end;
        }
        const std::string tag_name = to_lower_ascii(tag_body.substr(0, name_end));

        // Проверка на скрытый узел (защита от враждебного DOM Prompt Injection!)
        if (is_hidden_or_adversarial_tag(tag_body)) {
            ++snapshot_.stripped_hidden_injection_nodes;
            const std::string close_pat = "</" + tag_name + ">";
            const std::size_t close_pos = low_clean.find(close_pat, pos);
            if (close_pos != std::string::npos) {
                pos = close_pos + close_pat.size();
            }
            continue;
        }

        auto register_elem = [&](std::string role, std::string label, std::string val, std::string href, bool inter) {
            AxElementRef el;
            el.ref_id = "@e" + std::to_string(next_ref_num++);
            el.role = std::move(role);
            el.name = std::move(label);
            el.value = std::move(val);
            el.href = std::move(href);
            el.interactive = inter;
            ref_index_[el.ref_id] = snapshot_.elements.size();
            snapshot_.elements.push_back(std::move(el));
        };

        if (tag_name == "button" || tag_name == "a" || tag_name == "h1" || tag_name == "h2") {
            const std::string close_pat = "</" + tag_name + ">";
            const std::size_t close_pos = low_clean.find(close_pat, pos);
            std::string inner_txt;
            if (close_pos != std::string::npos) {
                inner_txt = strip_inner_tags(std::string_view(cleaned.data() + pos, close_pos - pos));
                pos = close_pos + close_pat.size();
            }
            if (inner_txt.empty()) {
                inner_txt = extract_attr(tag_body, "aria-label");
            }
            if (tag_name == "button") {
                register_elem("button", inner_txt, "", "", true);
            } else if (tag_name == "a") {
                register_elem("link", inner_txt, "", extract_attr(tag_body, "href"), true);
            } else {
                register_elem("heading", inner_txt, "", "", false);
            }
        } else if (tag_name == "input" || tag_name == "textarea" || tag_name == "select") {
            const std::string inp_type = to_lower_ascii(extract_attr(tag_body, "type"));
            if (inp_type == "hidden") continue;
            std::string label = extract_attr(tag_body, "aria-label");
            if (label.empty()) label = extract_attr(tag_body, "placeholder");
            if (label.empty()) label = extract_attr(tag_body, "name");
            const std::string val = extract_attr(tag_body, "value");
            std::string role = "textbox";
            if (inp_type == "checkbox") role = "checkbox";
            else if (inp_type == "submit" || inp_type == "button") role = "button";
            register_elem(std::move(role), std::move(label), std::move(val), "", true);
        }
    }
}

Result<std::string> NativeBrowserEngine::cdp_http_get(std::string_view path) const {
    const int fd = open_tcp_socket(cdp_host_, cdp_port_);
    if (fd < 0) {
        return std::unexpected(Error{ErrorCode::IoError, "CDP endpoint unreachable"});
    }
    std::ostringstream req;
    req << "GET " << path << " HTTP/1.1\r\nHost: " << cdp_host_ << ":" << cdp_port_
        << "\r\nConnection: close\r\n\r\n";
    const std::string req_str = req.str();
    (void)::send(fd, req_str.data(), static_cast<int>(req_str.size()), 0);

    std::string resp;
    std::array<char, 2048> buf{};
    for (;;) {
        const auto n = ::recv(fd, buf.data(), static_cast<int>(buf.size()), 0);
        if (n <= 0) break;
        resp.append(buf.data(), static_cast<std::size_t>(n));
    }
    close_native_socket(fd);

    const std::size_t body_pos = resp.find("\r\n\r\n");
    if (body_pos == std::string::npos) return resp;
    return resp.substr(body_pos + 4);
}

Status NativeBrowserEngine::attach_cdp_endpoint(std::string host, std::uint16_t port) {
    cdp_host_ = std::move(host);
    cdp_port_ = port;
    auto list_json = cdp_http_get("/json/list");
    if (!list_json) {
        cdp_connected_ = false;
        return std::unexpected(list_json.error());
    }
    const std::string ws_url = extract_json_field(*list_json, "webSocketDebuggerUrl");
    if (ws_url.empty()) {
        cdp_connected_ = false;
        return std::unexpected(Error{ErrorCode::ParseError, "No active CDP target in /json/list"});
    }
    // Извлекаем путь /devtools/page/... из ws://127.0.0.1:9222/devtools/page/...
    const std::size_t slash_pos = ws_url.find("/devtools/");
    cdp_ws_path_ = (slash_pos != std::string::npos) ? ws_url.substr(slash_pos) : "/devtools/browser";
    cdp_connected_ = true;
    return {};
}

Result<std::string> NativeBrowserEngine::cdp_send_json_rpc(
    std::string_view method,
    std::string_view params_json
) {
    if (!cdp_connected_) {
        return std::unexpected(Error{ErrorCode::IoError, "CDP WebSocket is not attached"});
    }
    const int fd = open_tcp_socket(cdp_host_, cdp_port_);
    if (fd < 0) {
        return std::unexpected(Error{ErrorCode::IoError, "Failed to open TCP socket to CDP"});
    }

    // RFC 6455 HTTP Upgrade Handshake
    std::ostringstream hs;
    hs << "GET " << cdp_ws_path_ << " HTTP/1.1\r\n"
       << "Host: " << cdp_host_ << ":" << cdp_port_ << "\r\n"
       << "Upgrade: websocket\r\n"
       << "Connection: Upgrade\r\n"
       << "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
       << "Sec-WebSocket-Version: 13\r\n\r\n";
    const std::string hs_s = hs.str();
    (void)::send(fd, hs_s.data(), static_cast<int>(hs_s.size()), 0);

    std::array<char, 1024> hs_resp{};
    const auto hs_n = ::recv(fd, hs_resp.data(), static_cast<int>(hs_resp.size()), 0);
    if (hs_n <= 0 || std::string_view(hs_resp.data(), static_cast<std::size_t>(hs_n)).find("101") == std::string_view::npos) {
        close_native_socket(fd);
        return std::unexpected(Error{ErrorCode::IoError, "CDP WebSocket 101 handshake rejected"});
    }

    std::ostringstream payload;
    payload << "{\"id\":" << (next_rpc_id_++) << ",\"method\":\"" << method
            << "\",\"params\":" << (params_json.empty() ? "{}" : params_json) << "}";
    const std::string body = payload.str();

    // Клиентский кадр RFC 6455 обязан быть замаскирован (FIN=1, opcode=0x1 text, MASK=1)
    std::vector<std::uint8_t> frame;
    frame.push_back(0x81U);
    const std::array<std::uint8_t, 4> mask_key{0x37U, 0xFAU, 0x21U, 0x3DU};
    if (body.size() < 126ULL) {
        frame.push_back(static_cast<std::uint8_t>(0x80U | body.size()));
    } else {
        frame.push_back(0x80U | 126U);
        frame.push_back(static_cast<std::uint8_t>((body.size() >> 8U) & 0xFFU));
        frame.push_back(static_cast<std::uint8_t>(body.size() & 0xFFU));
    }
    frame.insert(frame.end(), mask_key.begin(), mask_key.end());
    for (std::size_t i = 0; i < body.size(); ++i) {
        frame.push_back(static_cast<std::uint8_t>(body[i]) ^ mask_key[i & 3ULL]);
    }
    (void)::send(fd, reinterpret_cast<const char*>(frame.data()), static_cast<int>(frame.size()), 0);

    // Чтение ответного не-замаскированного фрейма от Chrome
    std::array<std::uint8_t, 2> hdr{};
    if (::recv(fd, reinterpret_cast<char*>(hdr.data()), 2, 0) != 2) {
        close_native_socket(fd);
        return std::unexpected(Error{ErrorCode::IoError, "Empty CDP WebSocket response"});
    }
    std::size_t len = hdr[1] & 0x7FU;
    if (len == 126U) {
        std::array<std::uint8_t, 2> ext{};
        (void)::recv(fd, reinterpret_cast<char*>(ext.data()), 2, 0);
        len = (static_cast<std::size_t>(ext[0]) << 8U) | ext[1];
    } else if (len == 127U) {
        std::array<std::uint8_t, 8> ext{};
        (void)::recv(fd, reinterpret_cast<char*>(ext.data()), 8, 0);
        len = 0;
        for (auto b : ext) len = (len << 8U) | b;
    }

    std::string reply(len, '\0');
    std::size_t got = 0;
    while (got < len) {
        const auto r = ::recv(fd, reply.data() + static_cast<int>(got), static_cast<int>(len - got), 0);
        if (r <= 0) break;
        got += static_cast<std::size_t>(r);
    }
    close_native_socket(fd);
    reply.resize(got);
    return reply;
}

Result<BrowserCommand> NativeBrowserEngine::parse_browser_call(std::string_view raw_call) {
    const std::string trimmed = collapse_ws(raw_call);
    if (trimmed.empty()) {
        return std::unexpected(Error{ErrorCode::ParseError, "Empty <browser_call> payload"});
    }

    BrowserCommand cmd{};
    if (trimmed.front() == '{') {
        cmd.op = to_lower_ascii(extract_json_field(trimmed, "op"));
        if (cmd.op.empty()) cmd.op = to_lower_ascii(extract_json_field(trimmed, "cmd"));
        cmd.target = extract_json_field(trimmed, "target");
        if (cmd.target.empty()) cmd.target = extract_json_field(trimmed, "ref");
        if (cmd.target.empty()) cmd.target = extract_json_field(trimmed, "url");
        cmd.value = extract_json_field(trimmed, "value");
        if (cmd.value.empty()) cmd.value = extract_json_field(trimmed, "text");
        const std::string io = to_lower_ascii(extract_json_field(trimmed, "interactive_only"));
        cmd.interactive_only = (io != "false");
    } else {
        // Короткий CLI-подобный синтаксис: `click @e2` или `fill @e1 "admin"` или `open https://...`
        std::istringstream iss(trimmed);
        iss >> cmd.op;
        cmd.op = to_lower_ascii(cmd.op);
        iss >> cmd.target;
        std::getline(iss, cmd.value);
        cmd.value = collapse_ws(cmd.value);
        if (cmd.value.size() >= 2 && cmd.value.front() == '"' && cmd.value.back() == '"') {
            cmd.value = cmd.value.substr(1, cmd.value.size() - 2);
        }
    }

    if (cmd.op.empty()) {
        return std::unexpected(Error{ErrorCode::ParseError, "Missing browser command op"});
    }
    return cmd;
}

Status NativeBrowserEngine::verify_url_safety(
    std::string_view url,
    symbolic::ClipsReteLtmsEngine* clips_guard
) const {
    const std::string low = to_lower_ascii(url);
    if (low.starts_with("file://") || low.starts_with("javascript:") || low.starts_with("vbscript:")) {
        if (clips_guard != nullptr) {
            (void)clips_guard->assert_fact("browser_nav", "blocked_scheme", low);
        }
        return std::unexpected(Error{
            ErrorCode::InvalidArgument,
            "SOAR+CLIPS Browser Shield blocked unsafe URI scheme: " + std::string(url)
        });
    }
    return {};
}

Result<std::string> NativeBrowserEngine::execute_verified(
    const BrowserCommand& cmd,
    symbolic::ClipsReteLtmsEngine* clips_guard
) {
    if (cmd.op == "open" || cmd.op == "navigate") {
        auto safe = verify_url_safety(cmd.target, clips_guard);
        if (!safe) return std::unexpected(safe.error());

        if (cdp_connected_) {
            const std::string params = "{\"url\":\"" + cmd.target + "\"}";
            (void)cdp_send_json_rpc("Page.navigate", params);
            auto dom_res = cdp_send_json_rpc(
                "Runtime.evaluate",
                "{\"expression\":\"document.documentElement.outerHTML\",\"returnByValue\":true}"
            );
            if (dom_res) {
                const std::string outer = extract_json_field(*dom_res, "value");
                if (!outer.empty()) {
                    load_html_document(cmd.target, outer);
                }
            }
        } else if (const auto it = virtual_pages_.find(cmd.target); it != virtual_pages_.end()) {
            load_html_document(cmd.target, it->second);
        } else {
            snapshot_.current_url = cmd.target;
        }
        if (clips_guard != nullptr) {
            (void)clips_guard->assert_fact("browser_session", "active_url", snapshot_.current_url);
        }
        return snapshot_.to_compact_prompt_block(cmd.interactive_only);
    }

    if (cmd.op == "snapshot") {
        return snapshot_.to_compact_prompt_block(cmd.interactive_only);
    }

    if (cmd.op == "fill" || cmd.op == "type") {
        const auto it = ref_index_.find(cmd.target);
        if (it == ref_index_.end()) {
            return std::unexpected(Error{ErrorCode::InvalidArgument, "Stale or unknown AxRef: " + cmd.target});
        }
        auto& el = snapshot_.elements[it->second];
        el.value = cmd.value;
        if (cdp_connected_) {
            (void)cdp_send_json_rpc("Input.insertText", "{\"text\":\"" + cmd.value + "\"}");
        }
        return snapshot_.to_compact_prompt_block(true);
    }

    if (cmd.op == "click") {
        const auto it = ref_index_.find(cmd.target);
        if (it == ref_index_.end()) {
            return std::unexpected(Error{ErrorCode::InvalidArgument, "Stale or unknown AxRef: " + cmd.target});
        }
        const auto clicked = snapshot_.elements[it->second];
        if (!clicked.href.empty()) {
            auto safe = verify_url_safety(clicked.href, clips_guard);
            if (!safe) return std::unexpected(safe.error());
            if (const auto vp = virtual_pages_.find(clicked.href); vp != virtual_pages_.end()) {
                load_html_document(clicked.href, vp->second);
            } else {
                snapshot_.current_url = clicked.href;
            }
        }
        return snapshot_.to_compact_prompt_block(true);
    }

    if (cmd.op == "eval_js") {
        if (cdp_connected_) {
            return cdp_send_json_rpc(
                "Runtime.evaluate",
                "{\"expression\":\"" + cmd.target + "\",\"returnByValue\":true}"
            );
        }
        return std::string("<browser_eval status=\"embedded_ok\"/>");
    }

    return std::unexpected(Error{ErrorCode::InvalidArgument, "Unsupported browser op: " + cmd.op});
}

bool NativeBrowserEngine::extract_pending_call_tag(
    std::string_view text,
    std::size_t search_from,
    std::size_t& out_tag_start,
    std::size_t& out_tag_end,
    std::string& out_inner_payload
) {
    constexpr std::string_view kOpen = "<browser_call>";
    constexpr std::string_view kClose = "</browser_call>";

    const std::size_t s = text.find(kOpen, search_from);
    if (s == std::string_view::npos) return false;
    const std::size_t e = text.find(kClose, s + kOpen.size());
    if (e == std::string_view::npos) return false;

    out_tag_start = s;
    out_tag_end = e + kClose.size();
    out_inner_payload = std::string(text.substr(s + kOpen.size(), e - (s + kOpen.size())));
    return true;
}

} // namespace fable::browser
