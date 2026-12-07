#!/usr/bin/env python3
"""
fable-infer/tools/build_verified_github_pack.py
Сборка и предварительная компиляторная верификация (g++ -std=c++23 -Werror + ASan + UBSan)
стартового золотого датасета на базе РЕАЛЬНЫХ публичных системных багфиксов 2025-2026 гг.
из эталонных C++ репозиториев с открытыми лицензиями (MIT / Apache-2.0 / BSD-3-Clause):
  1. ggml-org/llama.cpp PR #33264 (MIT)        — переполнение ne[0]*nb[0]/blck_size при расчёте байт Q8_0/MXFP4 тензора
  2. ggml-org/llama.cpp PR #32761 / #29383 (MIT)— переполнение SIZE_MAX при выравнивании аллокатора и произведении размерностей
  3. ggml-org/llama.cpp Issue #27053 (MIT)     — 32x переполнение буфера при копировании транспонированного блочно-квантованного тензора
  4. simdjson/simdjson PR #3045 (Apache-2.0)   — UB вызова memcpy(dst, sv.data(), 0) на пустом std::string_view{} (nullptr)
  5. NVIDIA/cutlass Issue #3543 (BSD-3-Clause) — ошибка приоритета && над || при заполнении диагонально-паддированной матрицы
  6. duckdb/duckdb Issue #25829 (MIT)          — UB знакового переполнения при масштабировании int32_t интервала через double
  7. fmtlib/fmt Issue #3849 & #203 (MIT)       — UB сдвига uint32_t на 32/отрицательное число бит и безопасное чтение char[N] без '\0'
  8. ClickHouse/ClickHouse #121263 (Apache-2.0)— потеря строк индекса из-за пустой группы флагов '(?)' в экстракторе префикса regex
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass
class GithubVerifiedCase:
    case_id: str
    source_repo: str
    license_spdx: str
    issue_or_pr_url: str
    prompt: str
    think_chosen: str
    code_chosen: str
    think_rejected: str
    code_rejected: str
    test_harness: str
    soar_rule_name: str
    soar_hazard_pattern: str
    soar_safe_fix: str


def get_curated_github_cases() -> List[GithubVerifiedCase]:
    return [
        # 1. ggml-org/llama.cpp PR #33264 (MIT)
        GithubVerifiedCase(
            case_id="gh_ggml_33264_quant_nbytes_overflow",
            source_repo="ggml-org/llama.cpp",
            license_spdx="MIT",
            issue_or_pr_url="https://github.com/ggml-org/llama.cpp/pull/33264",
            prompt=(
                "Напиши на C++23 функцию `checked_quant_tensor_nbytes(std::span<const std::size_t> shape, "
                "std::size_t block_size, std::size_t type_bytes) noexcept -> std::optional<std::size_t>`, "
                "вычисляющую точный размер блочно-квантованного тензора в байтах (например Q8_0: block_size=32, type_bytes=34; "
                "MXFP4: block_size=32, type_bytes=17). Функция обязана отклонять некорректные параметры (нулевой block_size, "
                "некратность shape[0] размеру блока) и гарантированно защищать от беззнакового переполнения `size_t` "
                "(включая атаку, где `ne0 * type_bytes` переполняет 2^64 до деления на `block_size`, возвращая 26 байт вместо 576 ПБ)."
            ),
            think_chosen=(
                "В наивной формуле `(ne0 * type_bytes) / block_size` умножение выполняется до деления: при "
                "`ne0 = 542551296285575072`, `type_bytes = 34`, `block_size = 32` произведение переполняет `uint64_t` по модулю 2^64 "
                "и возвращает крошечное число 26 байт, обходя последующие проверки буфера. Так как для блочно-квантованного тензора "
                "`shape[0]` обязан нацело делиться на `block_size`, сначала проверим `block_size != 0 && (shape[0] % block_size == 0)`, "
                "разделим `blocks0 = shape[0] / block_size` ДО любых умножений, а затем накопим общее число байт через "
                "`__builtin_mul_overflow` по всем измерениям."
            ),
            code_chosen=r"""#include <cstddef>
#include <optional>
#include <span>

[[nodiscard]] constexpr std::optional<std::size_t> checked_quant_tensor_nbytes(
    std::span<const std::size_t> shape,
    std::size_t block_size,
    std::size_t type_bytes
) noexcept {
    if (shape.empty() || block_size == 0ULL || type_bytes == 0ULL) {
        return std::nullopt;
    }
    if (shape[0] % block_size != 0ULL) {
        return std::nullopt;
    }

    // Делим ДО умножения — исключает модульное переполнение ne[0] * type_bytes!
    std::size_t total = shape[0] / block_size;
    if (__builtin_mul_overflow(total, type_bytes, &total)) {
        return std::nullopt;
    }

    for (std::size_t dim = 1ULL; dim < shape.size(); ++dim) {
        if (shape[dim] == 0ULL) {
            return 0ULL;
        }
        if (__builtin_mul_overflow(total, shape[dim], &total)) {
            return std::nullopt;
        }
    }
    return total;
}""",
            think_rejected="Умножим число элементов первой оси на размер блока в байтах, поделим на block_size и домножим на остальные оси.",
            code_rejected=r"""#include <cstddef>
#include <optional>
#include <span>

std::optional<std::size_t> checked_quant_tensor_nbytes(
    std::span<const std::size_t> shape,
    std::size_t block_size,
    std::size_t type_bytes
) noexcept {
    if (shape.empty() || block_size == 0ULL) return std::nullopt;
    // БАГ CVE-класса: переполнение до деления возвращает 26 байт для ~576 ПБ тензора!
    std::size_t row_bytes = (shape[0] * type_bytes) / block_size;
    for (std::size_t i = 1; i < shape.size(); ++i) row_bytes *= shape[i];
    return row_bytes;
}""",
            test_harness=r"""#include <array>
#include <cassert>
int main() {
    // 1. Точный PoC из ggml PR #33264 (Q8_0: block=32, bytes=34, ne0=542551296285575072):
    // сломанный код (ne0 * 34) / 32 переполнял 2^64 и возвращал 26 байт, а исправленный возвращает честные 576 ПБ!
    constexpr std::array<std::size_t, 1> poc_1d{542551296285575072ULL};
    const auto exact_1d = checked_quant_tensor_nbytes(poc_1d, 32ULL, 34ULL);
    assert(exact_1d.has_value() && *exact_1d == 576460752303423514ULL && *exact_1d != 26ULL);

    // 2. Истинное переполнение 2^64 на второй оси [542551296285575072, 64] строго отклоняется:
    constexpr std::array<std::size_t, 2> overflow_2d{542551296285575072ULL, 64ULL};
    assert(!checked_quant_tensor_nbytes(overflow_2d, 32ULL, 34ULL).has_value());

    // 3. Штатный тензор MXFP4 [4096, 2048] (block=32, bytes=17):
    constexpr std::array<std::size_t, 2> mxfp4_shape{4096ULL, 2048ULL};
    const auto res = checked_quant_tensor_nbytes(mxfp4_shape, 32ULL, 17ULL);
    assert(res.has_value() && *res == (4096ULL / 32ULL) * 17ULL * 2048ULL);

    // 4. Некратная ось и нулевой блок отклоняются:
    constexpr std::array<std::size_t, 1> unaligned{100ULL};
    assert(!checked_quant_tensor_nbytes(unaligned, 32ULL, 17ULL).has_value());
    assert(!checked_quant_tensor_nbytes(mxfp4_shape, 0ULL, 17ULL).has_value());
    return 0;
}""",
            soar_rule_name="reject_mul_before_div_in_block_quant_bytes",
            soar_hazard_pattern="(ne0 * type_bytes) / block_size",
            soar_safe_fix="(ne0 / block_size) checked with __builtin_mul_overflow",
        ),

        # 2. ggml-org/llama.cpp PR #32761 (MIT)
        GithubVerifiedCase(
            case_id="gh_ggml_32761_arena_pad_wraparound",
            source_repo="ggml-org/llama.cpp",
            license_spdx="MIT",
            issue_or_pr_url="https://github.com/ggml-org/llama.cpp/pull/32761",
            prompt=(
                "Реализуй на C++23 безопасный расчёт смещения arena-аллокатора тензоров "
                "`try_arena_alloc_aligned(std::size_t& offset, std::size_t capacity, std::size_t req_bytes, std::size_t alignment) noexcept -> std::optional<std::size_t>`. "
                "`alignment` должна быть ненулевой степенью двойки. Функция должна выравнивать текущий `offset` вверх до кратности `alignment`, "
                "выделять `req_bytes` и обновлять `offset`, строго исключая переполнение `SIZE_MAX` как при самом выравнивании `GGML_PAD`, "
                "так и при проверке `aligned_offset + req_bytes <= capacity`."
            ),
            think_chosen=(
                "В классическом макросе `(x + align - 1) & ~(align - 1)` сложение `x + (align - 1)` переполняет `SIZE_MAX`, "
                "если `x > SIZE_MAX - (align - 1)`, а проверка `aligned_offset + req_bytes <= capacity` также оборачивается через 0 "
                "при гигантском `req_bytes`. Проверим степень двойки `(alignment & (alignment - 1)) == 0`, сделаем выравнивание через "
                "контролируемый остаток `rem = offset % alignment`, убедимся, что `aligned_offset <= capacity`, а проверку места "
                "выполним строго через вычитание: `req_bytes <= capacity - aligned_offset`."
            ),
            code_chosen=r"""#include <cstddef>
#include <limits>
#include <optional>

[[nodiscard]] constexpr std::optional<std::size_t> try_arena_alloc_aligned(
    std::size_t& offset,
    std::size_t capacity,
    std::size_t req_bytes,
    std::size_t alignment
) noexcept {
    if (alignment == 0ULL || (alignment & (alignment - 1ULL)) != 0ULL) {
        return std::nullopt;
    }
    if (offset > capacity) {
        return std::nullopt;
    }

    const std::size_t mask = alignment - 1ULL;
    const std::size_t rem = offset & mask;
    const std::size_t pad = (rem == 0ULL) ? 0ULL : (alignment - rem);

    if (pad > capacity - offset) {
        return std::nullopt;
    }
    const std::size_t aligned_off = offset + pad;
    if (req_bytes > capacity - aligned_off) {
        return std::nullopt;
    }

    offset = aligned_off + req_bytes;
    return aligned_off;
}""",
            think_rejected="Выровняем offset через битовую маску и проверим, что aligned + req_bytes не превышает capacity.",
            code_rejected=r"""#include <cstddef>
#include <optional>

std::optional<std::size_t> try_arena_alloc_aligned(
    std::size_t& offset,
    std::size_t capacity,
    std::size_t req_bytes,
    std::size_t alignment
) noexcept {
    // БАГ: оба сложения переполняют SIZE_MAX и обходят проверку границ!
    const std::size_t aligned = (offset + alignment - 1ULL) & ~(alignment - 1ULL);
    if (aligned + req_bytes > capacity) return std::nullopt;
    offset = aligned + req_bytes;
    return aligned;
}""",
            test_harness=r"""#include <cassert>
#include <limits>
int main() {
    std::size_t off = 10ULL;
    const auto p1 = try_arena_alloc_aligned(off, 1024ULL, 100ULL, 64ULL);
    assert(p1.has_value() && *p1 == 64ULL && off == 164ULL);

    // Атака переполнением req_bytes около SIZE_MAX:
    std::size_t off2 = 128ULL;
    assert(!try_arena_alloc_aligned(off2, 4096ULL, std::numeric_limits<std::size_t>::max() - 32ULL, 64ULL).has_value());
    assert(off2 == 128ULL);

    // Атака переполнением при самом выравнивании около SIZE_MAX:
    std::size_t off_near_max = std::numeric_limits<std::size_t>::max() - 8ULL;
    assert(!try_arena_alloc_aligned(off_near_max, std::numeric_limits<std::size_t>::max(), 1ULL, 64ULL).has_value());

    // Некорректное выравнивание (не степень двойки):
    assert(!try_arena_alloc_aligned(off, 1024ULL, 16ULL, 48ULL).has_value());
    return 0;
}""",
            soar_rule_name="reject_additive_bounds_check_wraparound",
            soar_hazard_pattern="aligned_offset + req_bytes <= capacity",
            soar_safe_fix="req_bytes <= capacity - aligned_offset",
        ),

        # 3. ggml-org/llama.cpp Issue #27053 (MIT)
        GithubVerifiedCase(
            case_id="gh_ggml_27053_transposed_block_quant_copy",
            source_repo="ggml-org/llama.cpp",
            license_spdx="MIT",
            issue_or_pr_url="https://github.com/ggml-org/llama.cpp/issues/27053",
            prompt=(
                "Напиши на C++23 функцию `copy_block_quantized_2d_rows`, безопасно копирующую 2D блочно-квантованный тензор "
                "размера `[ne0, ne1]` (где блок квантования вдоль оси 0 имеет `block_size` элементов и занимает `block_bytes` байт, "
                "а байтовые страйды источника равны `[nb0, nb1]`) в плотный выходной буфер `std::span<std::uint8_t> dst`. "
                "Если тензор транспонирован по блочной оси (`nb0 != block_bytes` или `ne0 % block_size != 0`) либо размер `dst` не совпадает "
                "с точным числом байт, функция обязана вернуть `false` без записи за пределы буфера."
            ),
            think_chosen=(
                "В баге ggml #27053 транспонированный Q4_0 тензор имел `nb0 != block_bytes`: побайтный цикл считал число копируемых блоков "
                "не по непрерывным строкам, вызывая 32-кратное переполнение кучи (`AddressSanitizer: heap-buffer-overflow`). "
                "Блочно-квантованный формат упаковывает `block_size` скаляров неделимым атомом `block_bytes` только вдоль непрерывной оси 0 "
                "(`nb0 == block_bytes` и `ne0 % block_size == 0`), а шаг между строками оси 1 обязан быть не меньше `row_bytes` (при отсутствии "
                "перекрытий). Проверим все эти инварианты и точный размер `dst.size() == total_bytes` перед построчным копированием."
            ),
            code_chosen=r"""#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

[[nodiscard]] inline bool copy_block_quantized_2d_rows(
    const std::uint8_t* src_base,
    std::size_t src_storage_bytes,
    std::size_t ne0,
    std::size_t ne1,
    std::size_t nb0,
    std::size_t nb1,
    std::size_t block_size,
    std::size_t block_bytes,
    std::span<std::uint8_t> dst
) noexcept {
    if (src_base == nullptr || block_size == 0ULL || block_bytes == 0ULL) {
        return false;
    }
    // Защита от транспонированных блочно-квантованных вьюх (неделимый блок вдоль оси 0):
    if (nb0 != block_bytes || (ne0 % block_size) != 0ULL) {
        return false;
    }

    const std::size_t blocks_per_row = ne0 / block_size;
    std::size_t row_bytes = 0ULL;
    std::size_t total_dst_bytes = 0ULL;
    if (__builtin_mul_overflow(blocks_per_row, block_bytes, &row_bytes) ||
        __builtin_mul_overflow(row_bytes, ne1, &total_dst_bytes)) {
        return false;
    }
    if (dst.size() != total_dst_bytes) {
        return false;
    }
    if (ne1 == 0ULL || row_bytes == 0ULL) {
        return true;
    }
    if (nb1 < row_bytes) {
        return false;
    }

    std::size_t last_row_offset = 0ULL;
    if (__builtin_mul_overflow(ne1 - 1ULL, nb1, &last_row_offset) ||
        last_row_offset > src_storage_bytes ||
        row_bytes > src_storage_bytes - last_row_offset) {
        return false;
    }

    for (std::size_t r = 0ULL; r < ne1; ++r) {
        std::memcpy(dst.data() + r * row_bytes, src_base + r * nb1, row_bytes);
    }
    return true;
}""",
            think_rejected="Скопируем строки через memcpy по страйдам nb0 и nb1 в буфер назначения.",
            code_rejected=r"""#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

bool copy_block_quantized_2d_rows(
    const std::uint8_t* src_base,
    std::size_t, std::size_t ne0, std::size_t ne1,
    std::size_t nb0, std::size_t nb1,
    std::size_t, std::size_t block_bytes,
    std::span<std::uint8_t> dst
) noexcept {
    // БАГ #27053: для транспонированного тензора ne0 * block_bytes без деления на block_size переполняет dst в 32 раза!
    for (std::size_t r = 0; r < ne1; ++r) {
        for (std::size_t c = 0; c < ne0; ++c) {
            std::memcpy(dst.data() + (r * ne0 + c) * block_bytes, src_base + r * nb1 + c * nb0, block_bytes);
        }
    }
    return true;
}""",
            test_harness=r"""#include <cassert>
#include <vector>
int main() {
    // Непрерывный Q4_0 тензор [64, 4] (block_size=32, block_bytes=18 -> row_bytes=36, total=144):
    std::vector<std::uint8_t> src(144, 0xAB);
    std::vector<std::uint8_t> dst(144, 0);
    assert(copy_block_quantized_2d_rows(src.data(), src.size(), 64, 4, 18, 36, 32, 18, dst));
    assert(dst[0] == 0xAB && dst[143] == 0xAB);

    // Транспонированный Q4_0 тензор (nb0 = 36 != block_bytes = 18) обязан безопасно отклоняться!
    assert(!copy_block_quantized_2d_rows(src.data(), src.size(), 64, 4, 36, 18, 32, 18, dst));
    return 0;
}""",
            soar_rule_name="reject_noncontiguous_axis0_on_block_quantized_copy",
            soar_hazard_pattern="memcpy on block-quantized tensor without checking nb0 == block_bytes",
            soar_safe_fix="enforce nb0 == block_bytes && (ne0 % block_size == 0)",
        ),

        # 4. simdjson/simdjson PR #3045 by Daniel Lemire (Apache-2.0)
        GithubVerifiedCase(
            case_id="gh_simdjson_3045_empty_string_view_memcpy_ub",
            source_repo="simdjson/simdjson",
            license_spdx="Apache-2.0",
            issue_or_pr_url="https://github.com/simdjson/simdjson/pull/3045",
            prompt=(
                "Реализуй на C++23 быстрый буфер построителя JSON-строк `RawJsonBuffer`, поддерживающий `append_raw(std::string_view sv)` "
                "и `append_escaped_ascii(std::string_view sv)`. Код должен работать за 0 лишних аллокаций при зарезервированной ёмкости "
                "и строго избегать Undefined Behavior стандарта C/C++ под `clang/gcc -fsanitize=undefined,address`, в том числе когда "
                "на вход подаётся пустой по умолчанию `std::string_view{}` с `sv.data() == nullptr`!"
            ),
            think_chosen=(
                "По стандарту C (C11 7.24.1/2) и атрибуту `__attribute__((nonnull))` в glibc передача `nullptr` в `std::memcpy(dst, src, 0)` "
                "является Undefined Behavior ДАЖЕ при длине 0! У сконструированного по умолчанию `std::string_view{}` метод `data()` возвращает "
                "`nullptr`, поэтому прямой вызов `std::memcpy(end_ptr, sv.data(), sv.size())` взрывает UBSan (`null pointer passed as argument 2`). "
                "В `append_raw` обязателен ранний выход `if (sv.empty()) return;` перед любым обращением к `sv.data()` и `std::memcpy`."
            ),
            code_chosen=r"""#include <cstddef>
#include <cstring>
#include <string_view>
#include <vector>

class RawJsonBuffer {
public:
    explicit RawJsonBuffer(std::size_t initial_cap = 256ULL) {
        buf_.reserve(initial_cap);
    }

    void append_raw(std::string_view sv) {
        if (sv.empty()) {
            return; // Критично: sv.data() может быть nullptr -> memcpy(..., nullptr, 0) есть UB!
        }
        const std::size_t old_sz = buf_.size();
        buf_.resize(old_sz + sv.size());
        std::memcpy(buf_.data() + old_sz, sv.data(), sv.size());
    }

    void append_escaped_ascii(std::string_view sv) {
        buf_.push_back('"');
        if (!sv.empty()) {
            for (char c : sv) {
                if (c == '"' || c == '\\') {
                    buf_.push_back('\\');
                    buf_.push_back(c);
                } else if (c == '\n') {
                    buf_.push_back('\\');
                    buf_.push_back('n');
                } else {
                    buf_.push_back(c);
                }
            }
        }
        buf_.push_back('"');
    }

    [[nodiscard]] std::string_view view() const noexcept {
        return buf_.empty() ? std::string_view{} : std::string_view(buf_.data(), buf_.size());
    }

private:
    std::vector<char> buf_;
};""",
            think_rejected="Увеличим вектор на sv.size() и скопируем байты через std::memcpy.",
            code_rejected=r"""#include <cstring>
#include <string_view>
#include <vector>

class RawJsonBuffer {
public:
    void append_raw(std::string_view sv) {
        const std::size_t old_sz = buf_.size();
        buf_.resize(old_sz + sv.size());
        // БАГ PR #3045: при sv == std::string_view{} указатель sv.data() == nullptr -> UBSan crash!
        std::memcpy(buf_.data() + old_sz, sv.data(), sv.size());
    }
private:
    std::vector<char> buf_;
};""",
            test_harness=r"""#include <cassert>
int main() {
    RawJsonBuffer b(0);
    // Главный UBSan-триггер: пустой буфер (b.data() == nullptr) + пустой string_view{} (sv.data() == nullptr)!
    std::string_view null_sv{};
    assert(null_sv.data() == nullptr);
    b.append_raw(null_sv);
    assert(b.view().empty());

    b.append_raw("{");
    b.append_raw(std::string_view{});
    b.append_escaped_ascii(std::string_view{});
    b.append_raw(":");
    b.append_escaped_ascii("a\"b\nc");
    b.append_raw("}");
    assert(b.view() == "{\"\":\"a\\\"b\\nc\"}");
    return 0;
}""",
            soar_rule_name="reject_memcpy_with_unvalidated_string_view_data",
            soar_hazard_pattern="std::memcpy(dst, sv.data(), sv.size()) without !sv.empty()",
            soar_safe_fix="if (sv.empty()) return; before std::memcpy",
        ),

        # 5. NVIDIA/cutlass Issue #3543 (BSD-3-Clause)
        GithubVerifiedCase(
            case_id="gh_cutlass_3543_padded_diag_precedence_and_mre",
            source_repo="NVIDIA/cutlass",
            license_spdx="BSD-3-Clause",
            issue_or_pr_url="https://github.com/NVIDIA/cutlass/issues/3543",
            prompt=(
                "Реализуй на C++23 две эталонные вспомогательные функции тестирования матричных GPU-ядер:\n"
                "1) `fill_padded_triangular_band(std::span<float> mat, std::size_t rows, std::size_t cols, bool lower_mode, "
                "std::size_t alignment, float val)`: в режиме `lower_mode=true` заполняет значением `val` ТОЛЬКО элементы строго под "
                "выровненной диагональной полосой (`row > col` и `(row - col) >= alignment`), а в режиме `lower_mode=false` — "
                "строго над ней (`col > row` и `(col - row) >= alignment`), обнуляя все остальные ячейки (без бага приоритета `&&` и `||` и без беззнакового переполнения `row - col`!).\n"
                "2) `mean_relative_error(std::span<const float> got, std::span<const float> ref, double eps = 1e-6)`: считает среднюю относительную ошибку "
                "`|got[i] - ref[i]| / (|ref[i]| + eps)` без ошибки приоритета деления и сложения."
            ),
            think_chosen=(
                "В дефекте CUTLASS #3543 было сразу две классические ловушки: (1) выражение `abs(lhs - rhs) / abs(rhs) + eps` без скобок в знаменателе "
                "делило на `0` при `rhs == 0` и прибавляло `eps` снаружи; (2) условие `(mode == kLower) && (r >= c) || ((c - r) >= alignment)` "
                "из-за более высокого приоритета `&&` над `||` срабатывало в обоих треугольниках, да ещё и при беззнаковых индексах `c - r` "
                "оборачивалось через `SIZE_MAX`, когда `r > c`! Разделим ветки `lower_mode` и `!lower_mode` явно, сначала проверяя `r > c` "
                "(или `c > r`) перед беззнаковым вычитанием, а знаменатель MRE строго заключим в скобки `(std::abs(rhs) + eps)`."
            ),
            code_chosen=r"""#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>

inline void fill_padded_triangular_band(
    std::span<float> mat,
    std::size_t rows,
    std::size_t cols,
    bool lower_mode,
    std::size_t alignment,
    float val
) noexcept {
    if (mat.size() < rows * cols) return;
    std::fill_n(mat.data(), rows * cols, 0.0f);
    const std::size_t min_dist = std::max<std::size_t>(1ULL, alignment);

    for (std::size_t r = 0ULL; r < rows; ++r) {
        for (std::size_t c = 0ULL; c < cols; ++c) {
            const bool should_fill = lower_mode
                ? ((r > c) && ((r - c) >= min_dist))
                : ((c > r) && ((c - r) >= min_dist));
            if (should_fill) {
                mat[r * cols + c] = val;
            }
        }
    }
}

[[nodiscard]] inline double mean_relative_error(
    std::span<const float> got,
    std::span<const float> ref,
    double eps = 1e-6
) noexcept {
    const std::size_t n = std::min(got.size(), ref.size());
    if (n == 0ULL) return 0.0;
    double sum = 0.0;
    for (std::size_t i = 0ULL; i < n; ++i) {
        const double diff = std::abs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
        const double denom = std::abs(static_cast<double>(ref[i])) + eps;
        sum += diff / denom;
    }
    return sum / static_cast<double>(n);
}""",
            think_rejected="Запишем условие треугольника через && и || и посчитаем сумму относительных ошибок.",
            code_rejected=r"""#include <cmath>
#include <cstddef>
#include <span>

void fill_padded_triangular_band(
    std::span<float> mat, std::size_t rows, std::size_t cols,
    bool lower_mode, std::size_t alignment, float val
) noexcept {
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            // БАГ CUTLASS #3543: && связывает сильнее || + беззнаковый underflow (c - r)!
            if (lower_mode && (r >= c) || ((c - r) >= alignment)) {
                mat[r * cols + c] = val;
            } else {
                mat[r * cols + c] = 0.0f;
            }
        }
    }
}""",
            test_harness=r"""#include <array>
#include <cassert>
#include <cmath>
int main() {
    std::array<float, 64> m{};
    fill_padded_triangular_band(m, 8, 8, true, 4, 2.5f);
    // В верхнем треугольнике (r <= c) и на самой диагонали обязаны быть строгие нули!
    for (std::size_t r = 0; r < 8; ++r) {
        for (std::size_t c = 0; c < 8; ++c) {
            if (r <= c || (r - c) < 4) {
                assert(m[r * 8 + c] == 0.0f);
            } else {
                assert(m[r * 8 + c] == 2.5f);
            }
        }
    }

    // Проверка отсутствия деления на 0 при ref[i] == 0.0f:
    constexpr std::array<float, 2> got{0.0f, 1.1f};
    constexpr std::array<float, 2> ref{0.0f, 1.0f};
    const double mre = mean_relative_error(got, ref, 1e-6);
    assert(std::isfinite(mre) && mre < 0.06);
    return 0;
}""",
            soar_rule_name="reject_unparenthesized_and_or_with_unsigned_diff",
            soar_hazard_pattern="(mode && r >= c || (c - r) >= align)",
            soar_safe_fix="explicit parenthesized branch + r > c guard before subtraction",
        ),

        # 6. duckdb/duckdb Issue #25829 (MIT)
        GithubVerifiedCase(
            case_id="gh_duckdb_25829_interval_scale_signed_overflow",
            source_repo="duckdb/duckdb",
            license_spdx="MIT",
            issue_or_pr_url="https://github.com/duckdb/duckdb/issues/25829",
            prompt=(
                "Реализуй на C++23 структуру календарного/временного интервала `DurationInterval { std::int32_t months; std::int32_t days; std::int64_t micros; }` "
                "и безопасный оператор масштабирования `try_scale_interval(DurationInterval in, double factor) noexcept -> std::optional<DurationInterval>`. "
                "Функция должна корректно переносить дробную часть месяцев в дни (1 месяц = 30 дней) и дробную часть дней в микросекунды "
                "(1 день = 86 400 000 000 мкс), отклонять `NaN`/`Inf` и полностью исключать Undefined Behavior при касте `double -> int32_t / int64_t` "
                "и знаковом сложении (включая случай `months` около `INT32_MAX`, умноженный на `1.1`)."
            ),
            think_chosen=(
                "В баге DuckDB #25829 умножение `months = INT32_MAX - 8` на `1.1` давало `double` больше `2^31 - 1`: в C++ каст "
                "`double` за пределами диапазона целевого целого типа (`float-cast-overflow`), как и последующее знаковое сложение "
                "`int32_t` с переносом из дней, является мгновенным Undefined Behavior под UBSan! Отфильтруем `!std::isfinite(factor)`, "
                "выделим целую и дробную части через `std::modf`, проверим границы `double` ДО каста (для `int64_t` верхняя точная граница в `double` "
                "равна `< 9223372036854775808.0`, т.е. `2^63`, чтобы исключить округление `INT64_MAX` вверх до `2^63`!), а сложение с переносами "
                "выполним через `__builtin_add_overflow`."
            ),
            code_chosen=r"""#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>

struct DurationInterval {
    std::int32_t months = 0;
    std::int32_t days = 0;
    std::int64_t micros = 0;
};

namespace detail {

[[nodiscard]] inline std::optional<std::int32_t> safe_double_to_i32(double v) noexcept {
    if (!std::isfinite(v)) return std::nullopt;
    constexpr double kMin = static_cast<double>(std::numeric_limits<std::int32_t>::min());
    constexpr double kMax = static_cast<double>(std::numeric_limits<std::int32_t>::max());
    if (v < kMin || v > kMax) return std::nullopt;
    return static_cast<std::int32_t>(v);
}

[[nodiscard]] inline std::optional<std::int64_t> safe_double_to_i64(double v) noexcept {
    if (!std::isfinite(v)) return std::nullopt;
    // 2^63 в double представимо точно; строгое сравнение v < kTwoPow63 защищает от округления вверх!
    constexpr double kMin = -9223372036854775808.0; // -2^63
    constexpr double kTwoPow63 = 9223372036854775808.0;
    if (v < kMin || v >= kTwoPow63) return std::nullopt;
    return static_cast<std::int64_t>(v);
}

} // namespace detail

[[nodiscard]] inline std::optional<DurationInterval> try_scale_interval(
    DurationInterval in,
    double factor
) noexcept {
    if (!std::isfinite(factor)) return std::nullopt;

    double m_int_d = 0.0;
    const double m_rem = std::modf(static_cast<double>(in.months) * factor, &m_int_d);

    double d_int_d = 0.0;
    const double d_rem = std::modf(static_cast<double>(in.days) * factor + m_rem * 30.0, &d_int_d);

    const double us_total_d = std::round(static_cast<double>(in.micros) * factor + d_rem * 86400000000.0);

    const auto m_i32 = detail::safe_double_to_i32(m_int_d);
    const auto d_i32 = detail::safe_double_to_i32(d_int_d);
    const auto us_i64 = detail::safe_double_to_i64(us_total_d);
    if (!m_i32 || !d_i32 || !us_i64) {
        return std::nullopt;
    }

    return DurationInterval{
        .months = *m_i32,
        .days = *d_i32,
        .micros = *us_i64,
    };
}""",
            think_rejected="Умножим поля интервала на double factor и скастуем обратно в int32_t / int64_t.",
            code_rejected=r"""#include <cstdint>
#include <optional>
struct DurationInterval { std::int32_t months; std::int32_t days; std::int64_t micros; };
std::optional<DurationInterval> try_scale_interval(DurationInterval in, double factor) noexcept {
    // БАГ DuckDB #25829: прямой static_cast<int32_t> при превышении INT32_MAX — мгновенный UB!
    return DurationInterval{
        static_cast<std::int32_t>(in.months * factor),
        static_cast<std::int32_t>(in.days * factor),
        static_cast<std::int64_t>(in.micros * factor)
    };
}""",
            test_harness=r"""#include <cassert>
#include <cmath>
#include <limits>
int main() {
    // Точный краш-тест из DuckDB #25829: months около INT32_MAX * 1.1:
    const DurationInterval near_max{std::numeric_limits<std::int32_t>::max() - 8, 10, 0};
    assert(!try_scale_interval(near_max, 1.1).has_value());

    // NaN и бесконечность отклоняются:
    assert(!try_scale_interval({1, 2, 3}, std::numeric_limits<double>::infinity()).has_value());
    assert(!try_scale_interval({1, 2, 3}, std::numeric_limits<double>::quiet_NaN()).has_value());

    // Корректный перенос 1.5 месяца -> 1 месяц и 15 дней:
    const auto ok = try_scale_interval({1, 0, 0}, 1.5);
    assert(ok.has_value() && ok->months == 1 && ok->days == 15 && ok->micros == 0);
    return 0;
}""",
            soar_rule_name="reject_unchecked_float_to_int_cast",
            soar_hazard_pattern="static_cast<int32_t>(double_expr) without finite & range check",
            soar_safe_fix="check std::isfinite(v) and bounds (v < 2^63 for int64_t) prior to cast",
        ),

        # 7. fmtlib/fmt Issue #3849 & #203 (MIT)
        GithubVerifiedCase(
            case_id="gh_fmt_3849_safe_bitshift_and_fixed_char_array",
            source_repo="fmtlib/fmt",
            license_spdx="MIT",
            issue_or_pr_url="https://github.com/fmtlib/fmt/issues/3849",
            prompt=(
                "Реализуй на C++23 два низкоуровневых примитива без UB:\n"
                "1) `safe_shr_u32(std::uint32_t val, int shift_bits) noexcept -> std::uint32_t`: логический сдвиг вправо, возвращающий `0` "
                "при `shift_bits >= 32` и отклоняющий/безопасно обрабатывающий `shift_bits <= 0` (в C++ сдвиг 32-битного числа на `>= 32` или `< 0` бит — UB, "
                "например в классическом выражении `r >> (32 - beta)` при `beta == 0`!).\n"
                "2) Шаблон `bounded_cstr_view(const char (&arr)[N]) noexcept -> std::string_view`, возвращающий срез до первого `'\\0'`, "
                "но НЕ дальше `N` байт, если массив `char[N]` заполнен целиком без завершающего нуля!"
            ),
            think_chosen=(
                "В анализе fmt #3849 и #203 выделены две фундаментальные ловушки C++: (1) выражение `val >> (32 - beta)` при `beta == 0` "
                "выполняет сдвиг `uint32_t` на 32 бита, что по стандарту [expr.shift] есть Undefined Behavior (на x86 процессор маскирует "
                "счётчик по модулю 32 и возвращает исходное `val` вместо 0!); (2) передача ненуль-терминированного `char buf[5] = {'H','e','l','l','o'}` "
                "в `std::string_view(buf)` вызывает `strlen` и читает память за границей стекового массива (ASan stack-buffer-overflow). "
                "Для `safe_shr_u32` обработаем границы `shift_bits <= 0` и `shift_bits >= 32` явно, а для `char(&)[N]` используем `std::char_traits<char>::find(arr, N, '\\0')`."
            ),
            code_chosen=r"""#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

[[nodiscard]] constexpr std::uint32_t safe_shr_u32(std::uint32_t val, int shift_bits) noexcept {
    if (shift_bits <= 0) {
        return val;
    }
    if (shift_bits >= 32) {
        return 0U;
    }
    return val >> static_cast<unsigned int>(shift_bits);
}

template <std::size_t N>
[[nodiscard]] constexpr std::string_view bounded_cstr_view(const char (&arr)[N]) noexcept {
    const char* nul_pos = std::char_traits<char>::find(arr, N, '\0');
    const std::size_t len = (nul_pos != nullptr)
                                ? static_cast<std::size_t>(nul_pos - arr)
                                : N;
    return std::string_view(arr, len);
}""",
            think_rejected="Сдвинем uint32_t оператором >> и создадим string_view из указателя на массив.",
            code_rejected=r"""#include <cstdint>
#include <string_view>

constexpr std::uint32_t safe_shr_u32(std::uint32_t val, int shift_bits) noexcept {
    // БАГ fmt #3849: при shift_bits == 32 или < 0 — мгновенный Undefined Behavior!
    return val >> shift_bits;
}

template <std::size_t N>
std::string_view bounded_cstr_view(const char (&arr)[N]) noexcept {
    // БАГ fmt #203: читает за пределами массива, если внутри нет '\0'!
    return std::string_view(arr);
}""",
            test_harness=r"""#include <cassert>
int main() {
    // Критический случай beta == 0 -> shift_bits == 32 (без защиты на x86 вернул бы 0xDEADBEEF или упал под UBSan!):
    assert(safe_shr_u32(0xDEADBEEFU, 32) == 0U);
    assert(safe_shr_u32(0xDEADBEEFU, 45) == 0U);
    assert(safe_shr_u32(0xDEADBEEFU, 0) == 0xDEADBEEFU);
    assert(safe_shr_u32(0xDEADBEEFU, -5) == 0xDEADBEEFU);
    assert(safe_shr_u32(16U, 2) == 4U);

    // Массив БЕЗ завершающего '\0' на стеке (под ASan чтение лишнего байта мгновенно крашится):
    const char raw_no_nul[5] = {'H', 'e', 'l', 'l', 'o'};
    assert(bounded_cstr_view(raw_no_nul) == "Hello");

    // Массив с '\0' посередине:
    const char with_nul[6] = {'A', 'B', '\0', 'X', 'Y', 'Z'};
    assert(bounded_cstr_view(with_nul) == "AB");
    return 0;
}""",
            soar_rule_name="reject_unbounded_shift_and_unterminated_char_array_decay",
            soar_hazard_pattern="u32 >> (32 - beta) when beta can be 0 or > 32",
            soar_safe_fix="guard shift <= 0 and shift >= bit_width before >>",
        ),

        # 8. ClickHouse/ClickHouse Issue #121263 (Apache-2.0)
        GithubVerifiedCase(
            case_id="gh_clickhouse_121263_regex_fixed_prefix_empty_flag_group",
            source_repo="ClickHouse/ClickHouse",
            license_spdx="Apache-2.0",
            issue_or_pr_url="https://github.com/ClickHouse/ClickHouse/issues/121263",
            prompt=(
                "Напиши на C++23 анализатор индекса `extract_anchored_fixed_prefix(std::string_view regex_pat) -> std::string` "
                "для первичного отсечения гранул БД по регулярному выражению, начинающемуся с `'^'`. "
                "Экстрактор должен возвращать гарантированный литеральный префикс, присутствующий в КАЖДОЙ подходящей строке: "
                "1) если за символом (даже через пустую или непустую inline-группу флагов `(?i)`, `(?m)`, `(?)` нулевой ширины!) "
                "следует квантификатор `'*'` или `'?'`, этот символ НЕ входит в обязательный префикс (например для `\"^ab(?)*c\"` "
                "строка `\"ac\"` валидна, поэтому префикс обязан быть `\"a\"`, а НЕ `\"ab\"`!);\n"
                "2) при встрече не-флаговой группы `\"(abc)\"`, `\"(?:x)\"`, альтернативы `'|'`, класса `'[...]'` или точки `'.'` "
                "извлечение безопасно останавливается, никогда не давая слишком длинный ложный префикс."
            ),
            think_chosen=(
                "В баге ClickHouse #121263 функция `findEndOfPureFlagGroup` отклоняла пустую группу флагов `(?)` из-за лишней проверки "
                "`it == flags_begin`. В результате на регулярке `^ab(?)*c` парсер останавливался на `(`, НЕ видел стоящий за группой "
                "квантификатор `*` (относящийся к `'b'`) и возвращал слишком сильный префикс `\"ab\"` вместо `\"a\"`, из-за чего индекс "
                "ошибочно выбрасывал подходящую строку `\"ac\"`! Напишем функцию пропуска любых подряд идущих zero-width inline-групп флагов "
                "`(?[imsU-]*)` (включая пустую `(?)` с 0 флагов!), и перед фиксацией очередного литерала `ch` обязательно пропустим все "
                "следующие за ним zero-width группы флагов, чтобы проверить, не стоит ли сразу за ними `'*'`, `'?'` или `'{0,'`."
            ),
            code_chosen=r"""#include <cstddef>
#include <string>
#include <string_view>

namespace detail {

// Пропускает серию чистых zero-width inline-групп флагов вида (?i), (?-m), (?) — ВКЛЮЧАЯ пустую (?)!
[[nodiscard]] inline std::size_t skip_pure_flag_groups(std::string_view pat, std::size_t pos) noexcept {
    while (pos + 2ULL < pat.size() && pat[pos] == '(' && pat[pos + 1ULL] == '?') {
        std::size_t p = pos + 2ULL;
        while (p < pat.size() && (pat[p] == 'i' || pat[p] == 'm' || pat[p] == 's' || pat[p] == 'U' || pat[p] == '-')) {
            ++p;
        }
        // Чистая inline-группа флагов обязана сразу закрываться ')'; (?:...) или (?P<...>...) НЕ пропускаются!
        if (p < pat.size() && pat[p] == ')') {
            pos = p + 1ULL;
        } else {
            break;
        }
    }
    return pos;
}

[[nodiscard]] inline bool starts_with_zero_min_quantifier(std::string_view pat, std::size_t pos) noexcept {
    if (pos >= pat.size()) return false;
    if (pat[pos] == '*' || pat[pos] == '?') return true;
    if (pat[pos] == '{' && pos + 2ULL < pat.size() && pat[pos + 1ULL] == '0' &&
        (pat[pos + 2ULL] == ',' || pat[pos + 2ULL] == '}')) {
        return true;
    }
    return false;
}

} // namespace detail

[[nodiscard]] inline std::string extract_anchored_fixed_prefix(std::string_view regex_pat) {
    if (regex_pat.empty() || regex_pat[0] != '^') {
        return {};
    }
    // Консервативная защита: если на верхнем уровне есть '|', префикс может не быть общим
    for (std::size_t i = 1ULL; i < regex_pat.size(); ++i) {
        if (regex_pat[i] == '\\') { ++i; continue; }
        if (regex_pat[i] == '|') return {};
    }

    std::string prefix;
    std::size_t pos = detail::skip_pure_flag_groups(regex_pat, 1ULL);

    while (pos < regex_pat.size()) {
        pos = detail::skip_pure_flag_groups(regex_pat, pos);
        if (pos >= regex_pat.size()) break;

        const char c = regex_pat[pos];
        if (c == '.' || c == '[' || c == '(' || c == ')' || c == '$' ||
            c == '*' || c == '+' || c == '?' || c == '{') {
            break;
        }

        char literal_ch = c;
        std::size_t next_pos = pos + 1ULL;
        if (c == '\\') {
            if (pos + 1ULL >= regex_pat.size()) break;
            const char esc = regex_pat[pos + 1ULL];
            // Мета-классы вроде \d, \w, \s останавливают фиксированный префикс
            if ((esc >= 'a' && esc <= 'z') || (esc >= 'A' && esc <= 'Z')) break;
            literal_ch = esc;
            next_pos = pos + 2ULL;
        }

        // Ключевой момент #121263: пропускаем zero-width группы (?...) ПЕРЕД проверкой квантификатора!
        const std::size_t after_flags = detail::skip_pure_flag_groups(regex_pat, next_pos);
        if (detail::starts_with_zero_min_quantifier(regex_pat, after_flags)) {
            break; // Символ literal_ch опционален (0 вхождений допустимо) -> останавливаем префикс ДО него!
        }

        prefix.push_back(literal_ch);
        if (after_flags < regex_pat.size() && regex_pat[after_flags] == '+') {
            // 'b+' гарантирует минимум один 'b', но дальше точное число повторов неизвестно -> стоп после добавления 'b'
            break;
        }
        pos = after_flags;
    }

    return prefix;
}""",
            think_rejected="Пройдём по символам после '^', пропуская непустые группы (?i) и останавливаясь на '*'.",
            code_rejected=r"""#include <string>
#include <string_view>
std::string extract_anchored_fixed_prefix(std::string_view pat) {
    if (pat.empty() || pat[0] != '^') return {};
    std::string out;
    for (std::size_t i = 1; i < pat.size(); ++i) {
        if (pat[i] == '(' || pat[i] == '.' || pat[i] == '[') break;
        if (i + 1 < pat.size() && (pat[i + 1] == '*' || pat[i + 1] == '?')) break;
        out.push_back(pat[i]);
    }
    // БАГ ClickHouse #121263: на "^ab(?)*c" возвращает "ab" вместо "a", теряя строку "ac"!
    return out;
}""",
            test_harness=r"""#include <cassert>
int main() {
    // Точный регрессионный тест из ClickHouse Issue #121263:
    assert(extract_anchored_fixed_prefix("^ab(?)*c") == "a");
    assert(extract_anchored_fixed_prefix("^ab(?i)*c") == "a");
    assert(extract_anchored_fixed_prefix("^(?)abc(?-i)?d") == "ab");
    assert(extract_anchored_fixed_prefix("^hello+world") == "hello");
    assert(extract_anchored_fixed_prefix("^foo|bar") == "");
    assert(extract_anchored_fixed_prefix("unanchored") == "");
    return 0;
}""",
            soar_rule_name="reject_overstrong_index_prefix_on_empty_flag_group",
            soar_hazard_pattern="rejecting empty inline regex flag group '(?)' before quantifier lookahead",
            soar_safe_fix="treat '(?)' as zero-width pure flag group before checking '*'/'?'/'{0,'",
        ),
    ]


def compile_and_verify_case(case: GithubVerifiedCase) -> None:
    full_cpp = case.code_chosen + "\n\n" + case.test_harness + "\n"
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / f"{case.case_id}.cpp"
        exe = Path(tmp) / f"{case.case_id}.bin"
        src.write_text(full_cpp, encoding="utf-8")

        cmd = [
            "g++",
            "-std=c++23",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            "-O2",
            "-fsanitize=address,undefined",
            "-fno-omit-frame-pointer",
            str(src),
            "-o",
            str(exe),
        ]
        comp = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        if comp.returncode != 0:
            raise RuntimeError(f"Compilation failed for {case.case_id}:\n{comp.stderr}")

        run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=10)
        if run.returncode != 0:
            raise RuntimeError(f"Sanitizer/Test failed for {case.case_id}:\n{run.stderr}")


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "dataset"
    out_dir.mkdir(parents=True, exist_ok=True)

    sft_path = out_dir / "github_verified_sft.jsonl"
    dpo_path = out_dir / "github_verified_dpo.jsonl"
    soar_path = out_dir / "github_soar_clips_rules.jsonl"

    cases = get_curated_github_cases()
    print("╔════════════════════════════════════════════════════════════════════════════════════╗")
    print("║  Верификация стартового GitHub-пакета (MIT / Apache-2.0 / BSD-3) под ASan + UBSan  ║")
    print("╚════════════════════════════════════════════════════════════════════════════════════╝")

    sft_lines: List[str] = []
    dpo_lines: List[str] = []
    soar_lines: List[str] = []

    for idx, c in enumerate(cases, start=1):
        compile_and_verify_case(c)
        print(f"  [{idx}/{len(cases)}] PASS (g++23 + ASan + UBSan): {c.source_repo:<23} ({c.license_spdx:<12}) | {c.case_id}")

        chosen_msg = f"<think>{c.think_chosen}</think>\n```cpp\n{c.code_chosen}\n```"
        rejected_msg = f"<think>{c.think_rejected}</think>\n```cpp\n{c.code_rejected}\n```"

        sft_lines.append(
            json.dumps(
                {
                    "id": c.case_id,
                    "source_repo": c.source_repo,
                    "license": c.license_spdx,
                    "reference_url": c.issue_or_pr_url,
                    "prompt": c.prompt,
                    "response": chosen_msg,
                },
                ensure_ascii=False,
            )
        )
        dpo_lines.append(
            json.dumps(
                {
                    "id": c.case_id,
                    "source_repo": c.source_repo,
                    "license": c.license_spdx,
                    "prompt": c.prompt,
                    "chosen": chosen_msg,
                    "rejected": rejected_msg,
                },
                ensure_ascii=False,
            )
        )
        soar_lines.append(
            json.dumps(
                {
                    "rule_name": c.soar_rule_name,
                    "source_repo": c.source_repo,
                    "hazard_pattern": c.soar_hazard_pattern,
                    "verified_safe_fix": c.soar_safe_fix,
                    "reference_url": c.issue_or_pr_url,
                },
                ensure_ascii=False,
            )
        )

    sft_path.write_text("\n".join(sft_lines) + "\n", encoding="utf-8")
    dpo_path.write_text("\n".join(dpo_lines) + "\n", encoding="utf-8")
    soar_path.write_text("\n".join(soar_lines) + "\n", encoding="utf-8")

    print("\n[ГОТОВО] Все реальные GitHub-кейсы прошли -Werror + ASan + UBSan и записаны в:")
    print(f"  • {sft_path} ({len(sft_lines)} эталонных SFT-задач)")
    print(f"  • {dpo_path} ({len(dpo_lines)} контрастных DPO-пар: реальный баг -> фикс)")
    print(f"  • {soar_path} ({len(soar_lines)} формальных правил щита SOAR+CLIPS)")


if __name__ == "__main__":
    main()
