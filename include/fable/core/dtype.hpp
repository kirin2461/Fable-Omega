#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace fable {

// Типы весов и активаций с прицелом на NVIDIA Blackwell (RTX 5050 sm_120) и лучшие открытые практики
enum class DType : std::uint8_t {
    FP32 = 0,       // 4 байта (аккумуляторы, мастер-логиты, RoPE частоты)
    FP16 = 1,       // 2 байта (классический half)
    BF16 = 2,       // 2 байта (основной тип активаций современных LLM: Qwen3.5, DeepSeek-V3, Llama 4)
    FP8_E4M3 = 3,   // 1 байт  (идеален для KV-Cache, MLA латентов и Lightning Indexer на Ada/Blackwell)
    INT8 = 4,       // 1 байт
    INT4_AWQ = 5,   // 0.5 байта (упакован по 2 элемента в uint8_t)
    NVFP4_E2M1 = 6, // 0.5 байта (чистый 4-битный ниббл Blackwell Tensor Cores)
    MXFP4_E2M1 = 7, // 4.25 бит/парам. (стандарт OpenAI gpt-oss + Blackwell: 32 FP4 числа + 1 байт E8M0 скейла = 17 байт)
};

// Сколько элементов упаковано в один неделимый блок памяти фиксированного размера
[[nodiscard]] constexpr std::size_t dtype_block_elements(DType dt) noexcept {
    switch (dt) {
        case DType::INT4_AWQ:
        case DType::NVFP4_E2M1:
            return 2;  // 2 числа по 4 бита лежат в 1 байте
        case DType::MXFP4_E2M1:
            return 32; // Блок микро-скейлинга OCP MXFP4: 32 элемента на 1 общий скейл E8M0
        default:
            return 1;
    }
}

[[nodiscard]] constexpr std::size_t dtype_block_bytes(DType dt) noexcept {
    switch (dt) {
        case DType::FP32:       return 4;
        case DType::FP16:       return 2;
        case DType::BF16:       return 2;
        case DType::FP8_E4M3:   return 1;
        case DType::INT8:       return 1;
        case DType::INT4_AWQ:   return 1;  // 1 байт на 2 элемента
        case DType::NVFP4_E2M1: return 1;  // 1 байт на 2 элемента
        case DType::MXFP4_E2M1: return 17; // 16 байт данных (32x4 бит) + 1 байт общей экспоненты E8M0 = 4.25 бит/эл.
    }
    return 0;
}

[[nodiscard]] constexpr std::size_t compute_nbytes(std::size_t num_elements, DType dt) noexcept {
    const std::size_t block_elems = dtype_block_elements(dt);
    const std::size_t blocks = (num_elements + block_elems - 1) / block_elems;
    return blocks * dtype_block_bytes(dt);
}

[[nodiscard]] constexpr std::string_view dtype_name(DType dt) noexcept {
    switch (dt) {
        case DType::FP32:       return "F32";
        case DType::FP16:       return "F16";
        case DType::BF16:       return "BF16";
        case DType::FP8_E4M3:   return "F8_E4M3";
        case DType::INT8:       return "I8";
        case DType::INT4_AWQ:   return "I4_AWQ";
        case DType::NVFP4_E2M1: return "NVFP4_E2M1";
        case DType::MXFP4_E2M1: return "MXFP4_E2M1";
    }
    return "UNKNOWN";
}

} // namespace fable
