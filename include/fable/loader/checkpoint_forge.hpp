#pragma once

#include "fable/core/status.hpp"
#include "fable/model/config.hpp"
#include "fable/tokenizer/bpe_tokenizer.hpp"

#include <filesystem>
#include <string>

namespace fable {

struct CheckpointBundlePaths {
    std::filesystem::path directory;
    std::filesystem::path config_json;
    std::filesystem::path tokenizer_json;
    std::filesystem::path model_safetensors;
};

// Загрузчик config.json и автономная кузница валидных .safetensors чекпоинтов (с MXFP4_E2M1 весами!)
class CheckpointForge {
public:
    // Чтение ModelConfig из стандартного файла config.json
    [[nodiscard]] static Result<ModelConfig> load_config_json(const std::filesystem::path& config_path);

    // Сохранение ModelConfig в config.json
    [[nodiscard]] static Status save_config_json(
        const ModelConfig& cfg,
        const std::filesystem::path& config_path
    );

    // Автономная ковка реального гибридного чекпоинта Fable-Omega-Micro (MXFP4_E2M1 .safetensors + tokenizer.json + config.json).
    // В эмбеддинги и LM Head по правилу Хебба закладывается реалистичная траектория рассуждения <think>...</think>
    // И классическая нейронная ловушка (соблазн разыменовать *raw_ptr после std::move), чтобы протестировать
    // реальный перехват ошибки нейро-символьным ядром SOAR + CLIPS + Curry-Howard в сквозном инференсе!
    [[nodiscard]] static Result<CheckpointBundlePaths> forge_fable_omega_micro_bundle(
        const std::filesystem::path& target_dir
    );
};

} // namespace fable
