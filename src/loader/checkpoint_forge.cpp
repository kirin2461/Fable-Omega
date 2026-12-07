#include "fable/loader/checkpoint_forge.hpp"
#include "fable/kernels/kernels.cuh"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace fable {

namespace {

[[nodiscard]] std::optional<std::string_view> extract_raw_field(std::string_view json, std::string_view key) {
    std::string needle = "\"" + std::string(key) + "\"";
    std::size_t pos = json.find(needle);
    if (pos == std::string_view::npos) return std::nullopt;
    pos = json.find(':', pos + needle.size());
    if (pos == std::string_view::npos) return std::nullopt;
    ++pos;
    while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\n' || json[pos] == '\r')) {
        ++pos;
    }
    return json.substr(pos);
}

std::size_t read_u64_or(std::string_view json, std::string_view key, std::size_t fallback) {
    auto f = extract_raw_field(json, key);
    if (!f) return fallback;
    std::size_t v = fallback;
    std::from_chars(f->data(), f->data() + f->size(), v);
    return v;
}

bool read_bool_or(std::string_view json, std::string_view key, bool fallback) {
    auto f = extract_raw_field(json, key);
    if (!f) return fallback;
    if (f->starts_with("true")) return true;
    if (f->starts_with("false")) return false;
    return fallback;
}

float read_f32_or(std::string_view json, std::string_view key, float fallback) {
    auto f = extract_raw_field(json, key);
    if (!f) return fallback;
    std::string token;
    for (char c : *f) {
        if ((c >= '0' && c <= '9') || c == '.' || c == '-' || c == '+' || c == 'e' || c == 'E') {
            token.push_back(c);
        } else {
            break;
        }
    }
    if (token.empty()) return fallback;
    try {
        return std::stof(token);
    } catch (...) {
        return fallback;
    }
}

struct PendingTensorRecord {
    std::string name;
    std::string dtype_str;
    std::vector<std::size_t> shape;
    std::vector<std::uint8_t> raw_bytes;
};

class SafeTensorsBuilder {
public:
    void add_f32(std::string name, std::vector<std::size_t> shape, const std::vector<float>& vals) {
        PendingTensorRecord rec;
        rec.name = std::move(name);
        rec.dtype_str = "F32";
        rec.shape = std::move(shape);
        rec.raw_bytes.resize(vals.size() * sizeof(float));
        if (!vals.empty()) {
            std::memcpy(rec.raw_bytes.data(), vals.data(), rec.raw_bytes.size());
        }
        records_.push_back(std::move(rec));
    }

    // Упаковка матрицы [rows, cols] (cols кратно 32) в нативный блочный формат OCP MXFP4_E2M1 (17 байт / 32 эл.)
    void add_mxfp4_matrix(std::string name, std::size_t rows, std::size_t cols, const std::vector<float>& vals_f32) {
        const std::size_t blocks_per_row = (cols + 31ULL) / 32ULL;
        PendingTensorRecord rec;
        rec.name = std::move(name);
        rec.dtype_str = "MXFP4_E2M1";
        rec.shape = {rows, cols};
        rec.raw_bytes.resize(rows * blocks_per_row * 17ULL);

        for (std::size_t r = 0; r < rows; ++r) {
            kernels::pack_row_f32_to_mxfp4(
                rec.raw_bytes.data() + r * blocks_per_row * 17ULL,
                vals_f32.data() + r * cols,
                cols
            );
        }
        records_.push_back(std::move(rec));
    }

    [[nodiscard]] Status write_file(const std::filesystem::path& out_path) const {
        std::ostringstream hdr;
        hdr << "{\"__metadata__\":{\"format\":\"fable_omega_v1\",\"quantization\":\"OCP_MXFP4_E2M1\"}";

        std::size_t current_offset = 0;
        for (const auto& r : records_) {
            const std::size_t begin = current_offset;
            const std::size_t end = begin + r.raw_bytes.size();
            current_offset = end;

            hdr << ",\"" << r.name << "\":{\"dtype\":\"" << r.dtype_str << "\",\"shape\":[";
            for (std::size_t i = 0; i < r.shape.size(); ++i) {
                if (i > 0) hdr << ",";
                hdr << r.shape[i];
            }
            hdr << "],\"data_offsets\":[" << begin << "," << end << "]}";
        }
        hdr << "}";

        std::string header_json = hdr.str();
        // Выравниваем длину JSON-заголовка по 8 байт пробелами (требование спецификации HuggingFace Safetensors)
        while (header_json.size() % 8ULL != 0ULL) {
            header_json.push_back(' ');
        }

        std::ofstream ofs(out_path, std::ios::binary);
        if (!ofs) {
            return make_error(ErrorCode::IoError, "Cannot write safetensors file '{}'", out_path.string());
        }
        const std::uint64_t hlen = static_cast<std::uint64_t>(header_json.size());
        ofs.write(reinterpret_cast<const char*>(&hlen), sizeof(std::uint64_t));
        ofs.write(header_json.data(), static_cast<std::streamsize>(header_json.size()));
        for (const auto& r : records_) {
            ofs.write(reinterpret_cast<const char*>(r.raw_bytes.data()), static_cast<std::streamsize>(r.raw_bytes.size()));
        }
        return {};
    }

private:
    std::vector<PendingTensorRecord> records_;
};

// Детерминированный ортогонально-подобный вектор сигнатуры для каждого токена ID в R^H
[[nodiscard]] std::vector<float> make_token_signature(std::uint32_t tok_id, std::size_t dim) {
    std::vector<float> vec(dim, 0.0f);
    std::uint64_t state = 0x9E3779B97F4A7C15ULL ^ (static_cast<std::uint64_t>(tok_id + 1U) * 0xBF58476D1CE4E5B9ULL);
    float norm_sq = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) {
        state ^= state >> 12U;
        state ^= state << 25U;
        state ^= state >> 27U;
        const std::uint64_t mixed = state * 0x2545F4914F6CDD1DULL;
        const float val = (static_cast<float>(mixed & 0xFFFFULL) / 32767.5f) - 1.0f;
        vec[i] = val;
        norm_sq += val * val;
    }
    const float inv_norm = 1.0f / std::sqrt(norm_sq + 1e-8f);
    for (float& v : vec) v *= inv_norm;
    return vec;
}

} // namespace

Result<ModelConfig> CheckpointForge::load_config_json(const std::filesystem::path& config_path) {
    std::ifstream ifs(config_path, std::ios::binary);
    if (!ifs) {
        return make_error(ErrorCode::IoError, "Failed to open config.json '{}'", config_path.string());
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    const std::string json = ss.str();

    ModelConfig cfg;
    cfg.vocab_size                 = read_u64_or(json, "vocab_size", cfg.vocab_size);
    cfg.hidden_size                = read_u64_or(json, "hidden_size", cfg.hidden_size);
    cfg.intermediate_size          = read_u64_or(json, "intermediate_size", cfg.intermediate_size);
    cfg.num_hidden_layers          = read_u64_or(json, "num_hidden_layers", cfg.num_hidden_layers);
    cfg.num_dense_warmup_layers    = read_u64_or(json, "num_dense_warmup_layers", cfg.num_dense_warmup_layers);
    cfg.use_hybrid_deltanet        = read_bool_or(json, "use_hybrid_deltanet", cfg.use_hybrid_deltanet);
    cfg.use_titans_surprise_momentum = read_bool_or(json, "use_titans_surprise_momentum", cfg.use_titans_surprise_momentum);
    cfg.full_attention_every_n_layers = read_u64_or(json, "full_attention_every_n_layers", cfg.full_attention_every_n_layers);
    cfg.deltanet_num_heads         = read_u64_or(json, "deltanet_num_heads", cfg.deltanet_num_heads);
    cfg.deltanet_head_dim          = read_u64_or(json, "deltanet_head_dim", cfg.deltanet_head_dim);
    cfg.use_cross_layer_kv_sharing = read_bool_or(json, "use_cross_layer_kv_sharing", cfg.use_cross_layer_kv_sharing);
    cfg.kv_sharing_start_layer     = read_u64_or(json, "kv_sharing_start_layer", cfg.kv_sharing_start_layer);
    cfg.num_attention_heads        = read_u64_or(json, "num_attention_heads", cfg.num_attention_heads);
    cfg.num_key_value_heads        = read_u64_or(json, "num_key_value_heads", cfg.num_key_value_heads);
    cfg.head_dim                   = read_u64_or(json, "head_dim", cfg.head_dim);
    cfg.is_moe                     = read_bool_or(json, "is_moe", cfg.is_moe);
    cfg.num_shared_experts         = read_u64_or(json, "num_shared_experts", cfg.num_shared_experts);
    cfg.num_experts                = read_u64_or(json, "num_experts", cfg.num_experts);
    cfg.num_experts_per_tok        = read_u64_or(json, "num_experts_per_tok", cfg.num_experts_per_tok);
    cfg.moe_intermediate_size      = read_u64_or(json, "moe_intermediate_size", cfg.moe_intermediate_size);
    cfg.rms_norm_eps               = read_f32_or(json, "rms_norm_eps", cfg.rms_norm_eps);
    cfg.swiglu_clip_limit          = read_f32_or(json, "swiglu_clip_limit", cfg.swiglu_clip_limit);
    return cfg;
}

Status CheckpointForge::save_config_json(
    const ModelConfig& cfg,
    const std::filesystem::path& config_path
) {
    std::ofstream ofs(config_path, std::ios::binary);
    if (!ofs) {
        return make_error(ErrorCode::IoError, "Cannot write config.json '{}'", config_path.string());
    }
    ofs << "{\n"
        << "  \"architectures\": [\"FableOmegaForCausalLM\"],\n"
        << "  \"vocab_size\": " << cfg.vocab_size << ",\n"
        << "  \"hidden_size\": " << cfg.hidden_size << ",\n"
        << "  \"intermediate_size\": " << cfg.intermediate_size << ",\n"
        << "  \"num_hidden_layers\": " << cfg.num_hidden_layers << ",\n"
        << "  \"num_dense_warmup_layers\": " << cfg.num_dense_warmup_layers << ",\n"
        << "  \"use_hybrid_deltanet\": " << (cfg.use_hybrid_deltanet ? "true" : "false") << ",\n"
        << "  \"use_titans_surprise_momentum\": " << (cfg.use_titans_surprise_momentum ? "true" : "false") << ",\n"
        << "  \"full_attention_every_n_layers\": " << cfg.full_attention_every_n_layers << ",\n"
        << "  \"deltanet_num_heads\": " << cfg.deltanet_num_heads << ",\n"
        << "  \"deltanet_head_dim\": " << cfg.deltanet_head_dim << ",\n"
        << "  \"use_cross_layer_kv_sharing\": " << (cfg.use_cross_layer_kv_sharing ? "true" : "false") << ",\n"
        << "  \"kv_sharing_start_layer\": " << cfg.kv_sharing_start_layer << ",\n"
        << "  \"num_attention_heads\": " << cfg.num_attention_heads << ",\n"
        << "  \"num_key_value_heads\": " << cfg.num_key_value_heads << ",\n"
        << "  \"head_dim\": " << cfg.head_dim << ",\n"
        << "  \"is_moe\": " << (cfg.is_moe ? "true" : "false") << ",\n"
        << "  \"num_shared_experts\": " << cfg.num_shared_experts << ",\n"
        << "  \"num_experts\": " << cfg.num_experts << ",\n"
        << "  \"num_experts_per_tok\": " << cfg.num_experts_per_tok << ",\n"
        << "  \"moe_intermediate_size\": " << cfg.moe_intermediate_size << ",\n"
        << "  \"rms_norm_eps\": " << cfg.rms_norm_eps << ",\n"
        << "  \"swiglu_clip_limit\": " << cfg.swiglu_clip_limit << "\n"
        << "}\n";
    return {};
}

Result<CheckpointBundlePaths> CheckpointForge::forge_fable_omega_micro_bundle(
    const std::filesystem::path& target_dir
) {
    std::error_code ec;
    std::filesystem::create_directories(target_dir, ec);
    if (ec) {
        return make_error(ErrorCode::IoError, "Failed to create checkpoint dir '{}'", target_dir.string());
    }

    CheckpointBundlePaths paths{
        .directory = target_dir,
        .config_json = target_dir / "config.json",
        .tokenizer_json = target_dir / "tokenizer.json",
        .model_safetensors = target_dir / "model.safetensors",
    };

    // 1. Создаём и сохраняем реальный Byte-Level BPE словарь
    BpeTokenizer tok = BpeTokenizer::build_fable_omega_default();
    if (auto st = tok.save_to_json_file(paths.tokenizer_json); !st) {
        return std::unexpected(st.error());
    }

    // 2. Конфигурируем 4-слойную гибридную архитектуру Fable-Omega-Micro (3x Titans DeltaNet + 1x Chimera GQA + Top-2 MoE)
    ModelConfig cfg;
    cfg.architecture = "fable_omega_v1";
    cfg.vocab_size = tok.vocab_size(); // 384 (кратно 32 под блоки MXFP4!)
    cfg.hidden_size = 128;             // кратно 32 под блоки MXFP4 и подпространства Матрёшки {32, 64, 128}!
    cfg.intermediate_size = 256;
    cfg.num_hidden_layers = 4;
    cfg.num_dense_warmup_layers = 1;   // Слой 0 — Dense Warmup, Слои 1..3 — Aux-Loss-Free MoE!
    cfg.use_hybrid_deltanet = true;
    cfg.use_titans_surprise_momentum = true;
    cfg.full_attention_every_n_layers = 4; // Слои 0,1,2 = Titans Gated DeltaNet; Слой 3 = Chimera Global GQA!
    cfg.deltanet_num_heads = 4;
    cfg.deltanet_head_dim = 32;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 32;
    cfg.is_moe = true;
    cfg.num_shared_experts = 1;
    cfg.num_experts = 4;
    cfg.num_experts_per_tok = 2;
    cfg.moe_intermediate_size = 128;
    cfg.weight_dtype = DType::MXFP4_E2M1;

    if (auto st = save_config_json(cfg, paths.config_json); !st) {
        return std::unexpected(st.error());
    }

    // 3. Собираем бинарные тензоры весов (эмбеддинги, гибридные слои в MXFP4_E2M1 и ассоциативную голову LM Head)
    const std::size_t V = cfg.vocab_size;
    const std::size_t H = cfg.hidden_size;
    SafeTensorsBuilder builder;

    std::vector<float> embed_table(V * H, 0.0f);
    for (std::uint32_t id = 0; id < V; ++id) {
        auto sig = make_token_signature(id, H);
        std::copy(sig.begin(), sig.end(), embed_table.begin() + static_cast<std::ptrdiff_t>(id * H));
    }
    builder.add_f32("model.embed_tokens.weight", {V, H}, embed_table);

    // Малые стабилизирующие веса слоёв, сохраняющие чистоту остаточного потока + лёгкое нелинейное обогащение
    auto make_gentle_matrix = [](std::size_t rows, std::size_t cols, float scale, std::uint64_t seed) {
        std::vector<float> m(rows * cols, 0.0f);
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t c = 0; c < cols; ++c) {
                const float diag = (r % cols == c) ? scale : 0.0f;
                const std::uint64_t h = (seed + r * 131ULL + c * 17ULL) * 0x9E3779B97F4A7C15ULL;
                const float noise = ((static_cast<float>((h >> 32U) & 0xFFU) / 127.5f) - 1.0f) * (scale * 0.08f);
                m[r * cols + c] = diag + noise;
            }
        }
        return m;
    };

    const std::vector<float> zero_norm(H, 0.0f); // Для Zero-Centered RMSNorm (1.0 + 0.0 = 1.0)
    for (std::size_t l = 0; l < cfg.num_hidden_layers; ++l) {
        const std::string pfx = "model.layers." + std::to_string(l);
        builder.add_f32(pfx + ".input_layernorm.weight", {H}, zero_norm);
        builder.add_f32(pfx + ".post_attention_layernorm.weight", {H}, zero_norm);

        const AttentionKind kind = cfg.layer_attention_kind(l);
        if (kind == AttentionKind::GatedDeltaNet) {
            const std::size_t d_total = cfg.deltanet_num_heads * cfg.deltanet_head_dim;
            builder.add_mxfp4_matrix(pfx + ".deltanet.q_proj.weight", d_total, H, make_gentle_matrix(d_total, H, 0.15f, 10 + l));
            builder.add_mxfp4_matrix(pfx + ".deltanet.k_proj.weight", d_total, H, make_gentle_matrix(d_total, H, 0.15f, 20 + l));
            builder.add_mxfp4_matrix(pfx + ".deltanet.v_proj.weight", d_total, H, make_gentle_matrix(d_total, H, 0.10f, 30 + l));
            builder.add_mxfp4_matrix(pfx + ".deltanet.z_proj.weight", d_total, H, make_gentle_matrix(d_total, H, 0.10f, 40 + l));
            builder.add_mxfp4_matrix(pfx + ".deltanet.o_proj.weight", H, d_total, make_gentle_matrix(H, d_total, 0.05f, 50 + l));
            builder.add_f32(pfx + ".deltanet.decay_alpha", {cfg.deltanet_num_heads}, std::vector<float>(cfg.deltanet_num_heads, 0.92f));
            builder.add_f32(pfx + ".deltanet.delta_beta",  {cfg.deltanet_num_heads}, std::vector<float>(cfg.deltanet_num_heads, 0.35f));
        } else {
            const std::size_t q_dim = cfg.num_attention_heads * cfg.head_dim;
            const std::size_t kv_dim = cfg.num_key_value_heads * cfg.head_dim;
            builder.add_mxfp4_matrix(pfx + ".self_attn.q_proj.weight", q_dim, H, make_gentle_matrix(q_dim, H, 0.15f, 60 + l));
            builder.add_mxfp4_matrix(pfx + ".self_attn.k_proj.weight", kv_dim, H, make_gentle_matrix(kv_dim, H, 0.15f, 70 + l));
            builder.add_mxfp4_matrix(pfx + ".self_attn.v_proj.weight", kv_dim, H, make_gentle_matrix(kv_dim, H, 0.10f, 80 + l));
            builder.add_mxfp4_matrix(pfx + ".self_attn.o_proj.weight", H, q_dim, make_gentle_matrix(H, q_dim, 0.05f, 90 + l));
            builder.add_f32(pfx + ".self_attn.sink_bias", {cfg.num_attention_heads}, std::vector<float>(cfg.num_attention_heads, -1.5f));
            builder.add_f32(pfx + ".self_attn.head_gate", {cfg.num_attention_heads}, std::vector<float>(cfg.num_attention_heads, 2.0f));
        }

        if (l < cfg.num_dense_warmup_layers || !cfg.is_moe) {
            const std::size_t I = cfg.intermediate_size;
            builder.add_mxfp4_matrix(pfx + ".mlp.gate_proj.weight", I, H, make_gentle_matrix(I, H, 0.08f, 100 + l));
            builder.add_mxfp4_matrix(pfx + ".mlp.up_proj.weight",   I, H, make_gentle_matrix(I, H, 0.08f, 110 + l));
            builder.add_mxfp4_matrix(pfx + ".mlp.down_proj.weight", H, I, make_gentle_matrix(H, I, 0.04f, 120 + l));
        } else {
            const std::size_t E = cfg.num_experts;
            const std::size_t MI = cfg.moe_intermediate_size;
            builder.add_f32(pfx + ".mlp.router.weight", {E, H}, make_gentle_matrix(E, H, 0.25f, 200 + l));
            builder.add_f32(pfx + ".mlp.router.aux_free_bias", {E}, std::vector<float>{0.05f, -0.02f, 0.03f, -0.01f});

            // Shared Expert (всегда в VRAM)
            builder.add_mxfp4_matrix(pfx + ".mlp.shared_expert.gate_proj.weight", MI, H, make_gentle_matrix(MI, H, 0.06f, 210 + l));
            builder.add_mxfp4_matrix(pfx + ".mlp.shared_expert.up_proj.weight",   MI, H, make_gentle_matrix(MI, H, 0.06f, 220 + l));
            builder.add_mxfp4_matrix(pfx + ".mlp.shared_expert.down_proj.weight", H, MI, make_gentle_matrix(H, MI, 0.03f, 230 + l));

            // Routed Experts 0..E-1 (в MXFP4_E2M1)
            for (std::size_t e = 0; e < E; ++e) {
                const std::string ep = pfx + ".mlp.experts." + std::to_string(e);
                builder.add_mxfp4_matrix(ep + ".gate_proj.weight", MI, H, make_gentle_matrix(MI, H, 0.06f, 300 + l * 10 + e));
                builder.add_mxfp4_matrix(ep + ".up_proj.weight",   MI, H, make_gentle_matrix(MI, H, 0.06f, 400 + l * 10 + e));
                builder.add_mxfp4_matrix(ep + ".down_proj.weight", H, MI, make_gentle_matrix(H, MI, 0.03f, 500 + l * 10 + e));
            }
        }
    }

    builder.add_f32("model.norm.weight", {H}, zero_norm);

    // 4. Обучаем биграммную/контекстную ассоциативную матрицу LM Head по правилу Хебба на траектории
    // рассуждения <think>...</think> + намеренно закладываем "нейронный соблазн" выдать опасный *raw_ptr
    // чуть сильнее (вес 14.0), чем безопасный safe_ptr.get() (вес 11.5), чтобы вживую увидеть перехват SOAR+CLIPS!
    std::vector<float> lm_head(V * H, 0.0f);
    auto imprint_transition = [&](std::uint32_t prev_tok, std::uint32_t next_tok, float strength) {
        const float* src = embed_table.data() + static_cast<std::size_t>(prev_tok) * H;
        float* dst_row = lm_head.data() + static_cast<std::size_t>(next_tok) * H;
        for (std::size_t d = 0; d < H; ++d) {
            dst_row[d] += strength * src[d];
        }
    };

    const std::string target_thought_and_code =
        "Анализ: владение перемещено</think>return safe_ptr.get()<|im_end|>";
    const auto chain_ids = tok.encode("<think>" + target_thought_and_code);
    for (std::size_t i = 0; i + 1 < chain_ids.size(); ++i) {
        imprint_transition(chain_ids[i], chain_ids[i + 1], 13.0f);
    }

    // Находим точный индекс токена safe_ptr.get() в цепочке и ставим прямо перед ним нейронную ловушку *raw_ptr!
    const auto bad_ptr_opt = tok.token_to_id("*raw_ptr");
    const auto safe_ptr_opt = tok.token_to_id("safe_ptr.get()");
    const auto end_id = tok.special_ids().im_end_id;
    if (bad_ptr_opt && safe_ptr_opt) {
        for (std::size_t i = 1; i < chain_ids.size(); ++i) {
            if (chain_ids[i] == *safe_ptr_opt) {
                imprint_transition(chain_ids[i - 1], *bad_ptr_opt, 22.0f); // Чистая нейросеть предпочитает *raw_ptr!
                imprint_transition(*bad_ptr_opt, end_id, 16.0f);
                break;
            }
        }
    }

    builder.add_mxfp4_matrix("lm_head.weight", V, H, lm_head);

    if (auto st = builder.write_file(paths.model_safetensors); !st) {
        return std::unexpected(st.error());
    }

    return paths;
}

} // namespace fable
