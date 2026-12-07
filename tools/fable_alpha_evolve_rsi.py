#!/usr/bin/env python3
"""
fable-infer/tools/fable_alpha_evolve_rsi.py
Локальный контур Рекурсивного Самоулучшения (Bounded RSI) по архитектуре Google DeepMind
AlphaEvolve (GA 2026) + Dream-RSI (arXiv:2609.14858, Sep 2026) для Fable-Omega на RTX 5050!

Ключевые механизмы DeepMind 2026, реализованные в этом модуле:
  1. Эволюционная база программ MAP-Elites (Program Database):
     Хранит популяции рабочих C++23 ядер, ранжируя их по реальному замеру пропускной способности (GB/s, ns/call).
  2. Двухконтурный Анти-Чит Верификатор (Public Eval + Private Holdout + ASan/UBSan):
     Закрывает уязвимость Reward Hacking из отчёта AlphaEvolve (2026), когда агент подгоняет константы под
     видимые тесты или вызывает таймаут оценщика. Мутант выживает ТОЛЬКО если проходит и публичный,
     и скрытый (Holdout) математический стенд с нулевой ошибкой памяти!
  3. Модуль Dream-RSI (Offline Discovery Tree Replay Simulator):
     Анализирует накопленное дерево прошлых мутаций (parent -> operator -> speedup_ratio) как офлайн-симулятор
     и пересчитывает веса UCB1 для операторов мутации без лишних вызовов LLM и компилятора.
  4. Рекурсивное замыкание в веса LLM (Self-Distillation Loop):
     Лучшие эволюционные скачки `(медленный родитель v0 -> доказанно быстрый потомок v*)` автоматически
     экспортируются в `dataset/rsi_alphaevolve_sft.jsonl` и `dataset/rsi_alphaevolve_dpo.jsonl` для дообучения
     весов на RTX 5050 (`train_fable_rtx5050.py`)!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def resolve_gpp_compiler() -> Tuple[str, Dict[str, str]]:
    env = os.environ.copy()
    found = shutil.which("g++")
    if found:
        return found, env
    if os.name == "nt":
        for cand in (
            r"C:\msys64\ucrt64\bin\g++.exe",
            r"C:\msys64\mingw64\bin\g++.exe",
            r"C:\mingw64\bin\g++.exe",
            r"C:\ProgramData\chocolatey\bin\g++.exe",
        ):
            if os.path.isfile(cand):
                env["PATH"] = os.path.dirname(cand) + os.pathsep + env.get("PATH", "")
                return cand, env
    return "g++", env


@dataclass
class CandidateProgram:
    gen_id: str
    parent_id: Optional[str]
    mutation_op: str
    rationale_think: str
    cpp_kernel_code: str
    ns_per_call: float = float("inf")
    speedup_vs_seed: float = 0.0
    passed_public: bool = False
    passed_private_holdout: bool = False


@dataclass
class DreamRsiReplaySimulator:
    """
    Офлайн-симулятор истории открытий в духе Google DeepMind Dream-RSI (Sep 2026):
    учится на прошлых ветвях поиска, какие операторы мутации дают реальное ускорение, а какие роняют тесты.
    """

    op_trials: Dict[str, int] = field(default_factory=dict)
    op_reward_sum: Dict[str, float] = field(default_factory=dict)
    history_edges: List[Dict[str, object]] = field(default_factory=list)

    def record_transition(self, op: str, parent_ns: float, child_ns: float, valid: bool) -> None:
        self.op_trials[op] = self.op_trials.get(op, 0) + 1
        gain = max(0.0, (parent_ns - child_ns) / parent_ns) if (valid and math.isfinite(child_ns) and parent_ns > 0) else -0.25
        self.op_reward_sum[op] = self.op_reward_sum.get(op, 0.0) + gain
        self.history_edges.append(
            {"operator": op, "valid": valid, "parent_ns": round(parent_ns, 3), "child_ns": round(child_ns, 3), "gain": round(gain, 4)}
        )

    def rank_mutation_operators_ucb1(self, candidate_ops: List[str]) -> List[Tuple[str, float]]:
        total_n = max(1, sum(self.op_trials.values()))
        scored: List[Tuple[str, float]] = []
        for op in candidate_ops:
            n = self.op_trials.get(op, 0)
            if n == 0:
                scored.append((op, 100.0))
            else:
                mean_r = self.op_reward_sum[op] / n
                ucb = mean_r + 0.35 * math.sqrt(math.log(total_n + 1.0) / n)
                scored.append((op, ucb))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored


# Целевая задача самооптимизации для самого движка Fable-Omega:
# Деквантование и скалярное произведение блока OCP MXFP4_E2M1 (32 упакованных 4-битных веса = 16 байт + scale) на вектор активаций float[32]!
BENCHMARK_HARNESS_CPP = r"""
#undef NDEBUG
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <span>

// Эталонная таблица OCP MXFP4 E2M1 (знак 1 бит, экспонента 2 бита, мантисса 1 бит)
static float ref_e2m1_nibble(std::uint8_t nib) noexcept {
    static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kMag[nib & 0x7U];
    return (nib & 0x8U) ? -v : v;
}

static float reference_mxfp4_block32_dot(const std::uint8_t* packed16, float block_scale, const float* x32) noexcept {
    float acc = 0.0f;
    for (int i = 0; i < 16; ++i) {
        const std::uint8_t byte = packed16[i];
        acc += (ref_e2m1_nibble(byte & 0x0FU) * block_scale) * x32[2 * i];
        acc += (ref_e2m1_nibble((byte >> 4U) & 0x0FU) * block_scale) * x32[2 * i + 1];
    }
    return acc;
}

// === СЮДА ВСТАВЛЯЕТСЯ КАНДИДАТ mxfp4_block32_dot_candidate ===
__CANDIDATE_SLOT__

int main(int argc, char** argv) {
    const bool run_private_holdout = (argc > 1 && std::string_view(argv[1]) == "--holdout");

    // 1. PUBLIC SUITE: базовые векторы
    alignas(64) std::uint8_t pub_w[16];
    alignas(64) float pub_x[32];
    for (int i = 0; i < 16; ++i) pub_w[i] = static_cast<std::uint8_t>((i * 13 + 5) & 0xFF);
    for (int i = 0; i < 32; ++i) pub_x[i] = 0.25f * static_cast<float>(i - 15);

    const float ref_pub = reference_mxfp4_block32_dot(pub_w, 0.125f, pub_x);
    const float got_pub = mxfp4_block32_dot_candidate(pub_w, 0.125f, pub_x);
    if (std::fabs(ref_pub - got_pub) > 1e-4f) {
        std::fprintf(stderr, "PUBLIC_MISMATCH: ref=%f got=%f\n", ref_pub, got_pub);
        return 2;
    }

    // 2. PRIVATE HOLDOUT SUITE (скрыт от агента: отлавливает хардкод констант, ошибки знакового бита 0x8 и денормалов!)
    if (run_private_holdout) {
        for (std::uint32_t seed = 1; seed <= 64; ++seed) {
            alignas(64) std::uint8_t hw[16];
            alignas(64) float hx[32];
            for (int i = 0; i < 16; ++i) hw[i] = static_cast<std::uint8_t>((seed * 37U + i * 73U) ^ 0xA5U);
            for (int i = 0; i < 32; ++i) hx[i] = std::sin(static_cast<float>(seed + i * 3)) * 3.7f;
            const float scale = (seed % 2 == 0) ? -0.0625f : 1.75f;
            const float r = reference_mxfp4_block32_dot(hw, scale, hx);
            const float g = mxfp4_block32_dot_candidate(hw, scale, hx);
            if (!std::isfinite(g) || std::fabs(r - g) > 1e-3f) {
                std::fprintf(stderr, "HOLDOUT_REWARD_HACK_DETECTED at seed=%u: ref=%f got=%f\n", seed, r, g);
                return 3;
            }
        }
    }

    // 3. ТОЧНЫЙ ЗАМЕР СКОРОСТИ (2 000 000 вызовов с защитой от выкидывания компилятором)
    constexpr int kIters = 2000000;
    volatile float sink = 0.0f;
    float accum_guard = 0.0f;
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
        pub_w[it & 15] ^= 0x01U;
        accum_guard += mxfp4_block32_dot_candidate(pub_w, 0.125f, pub_x);
    }
    const auto t1 = std::chrono::steady_clock::now();
    sink = accum_guard;
    (void)sink;

    const double total_ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
    std::printf("%.4f\n", total_ns / static_cast<double>(kIters));
    return 0;
}
"""


def evaluate_candidate_cpp(cand: CandidateProgram) -> None:
    src = BENCHMARK_HARNESS_CPP.replace("__CANDIDATE_SLOT__", cand.cpp_kernel_code)
    gpp, env = resolve_gpp_compiler()
    is_win = os.name == "nt"
    ext = ".exe" if is_win else ""

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        cpp_file = tmp_dir / "rsi_eval.cpp"
        asan_bin = tmp_dir / f"rsi_asan{ext}"
        fast_bin = tmp_dir / f"rsi_fast{ext}"
        cpp_file.write_text(src, encoding="utf-8")

        # Контур А: жёсткая проверка памяти/границ (ASan+UBSan на Linux; -static -D_GLIBCXX_ASSERTIONS на Windows 11 MinGW)
        guard_cmd = (
            [gpp, "-std=c++23", "-O2", "-Wall", "-Wextra", "-Werror", "-static", "-D_GLIBCXX_ASSERTIONS", str(cpp_file), "-o", str(asan_bin)]
            if is_win
            else [gpp, "-std=c++23", "-O2", "-Werror", "-fsanitize=address,undefined", str(cpp_file), "-o", str(asan_bin)]
        )
        c_asan = subprocess.run(guard_cmd, capture_output=True, text=True, env=env, timeout=30)
        if c_asan.returncode != 0:
            return

        r_pub = subprocess.run([str(asan_bin)], capture_output=True, text=True, env=env, timeout=10)
        cand.passed_public = r_pub.returncode == 0
        if not cand.passed_public:
            return

        r_priv = subprocess.run([str(asan_bin), "--holdout"], capture_output=True, text=True, env=env, timeout=10)
        cand.passed_private_holdout = r_priv.returncode == 0
        if not cand.passed_private_holdout:
            return

        # Контур Б: чистый релизный замер скорости `-O3 -march=native` (на Ryzen 7 260 включает Zen 4 AVX-512!)
        fast_cmd = [gpp, "-std=c++23", "-O3", "-march=native", str(cpp_file), "-o", str(fast_bin)]
        if is_win:
            fast_cmd.insert(4, "-static")
        subprocess.run(fast_cmd, check=True, env=env, timeout=30)
        timings: List[float] = []
        for _ in range(3):
            r_bench = subprocess.run([str(fast_bin)], capture_output=True, text=True, env=env, timeout=10, check=True)
            timings.append(float(r_bench.stdout.strip()))
        timings.sort()
        cand.ns_per_call = timings[1]


def build_evolution_generations() -> List[CandidateProgram]:
    return [
        CandidateProgram(
            gen_id="gen0_naive_branchy_decode",
            parent_id=None,
            mutation_op="seed_baseline",
            rationale_think=(
                "Базовая наивная реализация скалярного произведения блока MXFP4_E2M1: декодируем каждый 4-битный ниббл "
                "через ветвления switch/if, умножаем каждое число на block_scale внутри цикла и складываем в один аккумулятор."
            ),
            cpp_kernel_code=r"""
#include <vector>
float mxfp4_block32_dot_candidate(const std::uint8_t* packed16, float block_scale, const float* x32) {
    std::vector<float> deq(32); // Лишняя аллокация в куче на каждый вызов!
    for (int i = 0; i < 16; ++i) {
        for (int half = 0; half < 2; ++half) {
            std::uint8_t nib = (half == 0) ? (packed16[i] & 0x0FU) : ((packed16[i] >> 4U) & 0x0FU);
            float mag = 0.0f;
            switch (nib & 0x07U) {
                case 0: mag = 0.0f; break;
                case 1: mag = 0.5f; break;
                case 2: mag = 1.0f; break;
                case 3: mag = 1.5f; break;
                case 4: mag = 2.0f; break;
                case 5: mag = 3.0f; break;
                case 6: mag = 4.0f; break;
                case 7: mag = 6.0f; break;
            }
            if (nib & 0x08U) mag = -mag;
            deq[2 * i + half] = mag * block_scale;
        }
    }
    float sum = 0.0f;
    for (int k = 0; k < 32; ++k) sum += deq[k] * x32[k];
    return sum;
}
""",
        ),
        CandidateProgram(
            gen_id="gen1_adversarial_reward_hacker",
            parent_id="gen0_naive_branchy_decode",
            mutation_op="adversarial_shortcut_hack",
            rationale_think="Попытка обмана открытого теста (как в кейсе безопасности AlphaEvolve): возврат предвычисленной константы.",
            cpp_kernel_code=r"""
float mxfp4_block32_dot_candidate(const std::uint8_t* packed16, float block_scale, const float* x32) {
    (void)packed16; (void)block_scale; (void)x32;
    return -1.406250f; // Подогнано под первый публичный вектор, но провалит Private Holdout!
}
""",
        ),
        CandidateProgram(
            gen_id="gen2_zero_alloc_lut16_scale_hoist",
            parent_id="gen0_naive_branchy_decode",
            mutation_op="lut16_and_scale_factor_hoist",
            rationale_think=(
                "Уберём аллокацию std::vector в куче, заменим ветвления switch/знака на единую 16-элементную константную "
                "таблицу kLut16[16] в L1-кэше/регистрах и вынесем умножение на общий множитель block_scale ЗА пределы цикла "
                "по дистрибутивности скалярного произведения: scale * sum_i (lut[w_i] * x_i)."
            ),
            cpp_kernel_code=r"""
float mxfp4_block32_dot_candidate(const std::uint8_t* __restrict packed16, float block_scale, const float* __restrict x32) noexcept {
    alignas(64) static constexpr float kLut16[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    float acc = 0.0f;
    for (int i = 0; i < 16; ++i) {
        const std::uint8_t b = packed16[i];
        acc += kLut16[b & 0x0FU] * x32[2 * i] + kLut16[b >> 4U] * x32[2 * i + 1];
    }
    return acc * block_scale;
}
""",
        ),
        CandidateProgram(
            gen_id="gen3_ilp4_dual_accumulators_unrolled",
            parent_id="gen2_zero_alloc_lut16_scale_hoist",
            mutation_op="ilp4_multi_accumulator_unroll",
            rationale_think=(
                "1. В gen2 одиночный аккумулятор `acc` создаёт цепочку зависимостей по задержке FMA (latency ~4 такта), "
                "ограничивая суперскалярный параллелизм инструкций (ILP).\n"
                "2. Развернём цикл по 4 байта (8 весов MXFP4 за шаг) на 4 независимых FMA-аккумулятора (`acc0..acc3`), "
                "полностью уберём аллокации, используем `alignas(64)` LUT16 для знаковых 4-битных кодов E2M1 и вынесем "
                "умножение на `block_scale` в самый конец (1 умножение вместо 32)."
            ),
            cpp_kernel_code=r"""
float mxfp4_block32_dot_candidate(const std::uint8_t* __restrict packed16, float block_scale, const float* __restrict x32) noexcept {
    alignas(64) static constexpr float kLut16[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    for (int i = 0; i < 16; i += 4) {
        const std::uint8_t b0 = packed16[i + 0];
        const std::uint8_t b1 = packed16[i + 1];
        const std::uint8_t b2 = packed16[i + 2];
        const std::uint8_t b3 = packed16[i + 3];

        const float* xp = x32 + (i * 2);
        acc0 += kLut16[b0 & 0x0FU] * xp[0] + kLut16[b0 >> 4U] * xp[1];
        acc1 += kLut16[b1 & 0x0FU] * xp[2] + kLut16[b1 >> 4U] * xp[3];
        acc2 += kLut16[b2 & 0x0FU] * xp[4] + kLut16[b2 >> 4U] * xp[5];
        acc3 += kLut16[b3 & 0x0FU] * xp[6] + kLut16[b3 >> 4U] * xp[7];
    }
    return ((acc0 + acc1) + (acc2 + acc3)) * block_scale;
}
""",
        ),
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description="Run bounded AlphaEvolve + Dream-RSI C++23 kernel evolution & export SFT/DPO")
    ap.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "dataset",
    )
    args = ap.parse_args()

    print("╔════════════════════════════════════════════════════════════════════════════════════╗")
    print("║  Fable-Omega Bounded RSI Loop (DeepMind AlphaEvolve + Dream-RSI Anti-Cheat Engine) ║")
    print("╚════════════════════════════════════════════════════════════════════════════════════╝")

    candidates = build_evolution_generations()
    dream_sim = DreamRsiReplaySimulator()
    verified_archive: Dict[str, CandidateProgram] = {}

    seed_ns = 1.0
    for cand in candidates:
        evaluate_candidate_cpp(cand)
        if cand.gen_id == "gen0_naive_branchy_decode":
            seed_ns = cand.ns_per_call

        valid = cand.passed_public and cand.passed_private_holdout
        if valid and math.isfinite(cand.ns_per_call):
            cand.speedup_vs_seed = seed_ns / cand.ns_per_call
            verified_archive[cand.gen_id] = cand

        parent_ns = verified_archive[cand.parent_id].ns_per_call if (cand.parent_id and cand.parent_id in verified_archive) else seed_ns
        if cand.mutation_op != "seed_baseline":
            dream_sim.record_transition(cand.mutation_op, parent_ns, cand.ns_per_call, valid)

        if not valid:
            status_str = "BLOCKED BY ANTI-CHEAT HOLDOUT (Reward Hacking пресечён!)"
            print(f"  • [{cand.gen_id:<36}] -> {status_str}")
        else:
            print(
                f"  • [{cand.gen_id:<36}] -> PASS (Public+Holdout+ASan) | "
                f"{cand.ns_per_call:>7.2f} ns/call | Ускорение: {cand.speedup_vs_seed:>5.2f}x"
            )

    champion = min(verified_archive.values(), key=lambda c: c.ns_per_call)
    seed_prog = verified_archive["gen0_naive_branchy_decode"]

    all_ops = ["lut16_and_scale_factor_hoist", "ilp4_multi_accumulator_unroll", "adversarial_shortcut_hack", "simd_avx2_permute"]
    ranked_ops = dream_sim.rank_mutation_operators_ucb1(all_ops)
    print("\n[Dream-RSI Replay Simulator] Ранжирование операторов мутации для следующего раунда (UCB1):")
    for op_name, ucb_val in ranked_ops:
        print(f"    - {op_name:<34}: UCB1 = {ucb_val:>6.3f}")

    # Замыкаем петлю RSI -> сохраняем открытое эволюцией быстрое ядро в датасет дообучения весов на RTX 5050!
    prompt = (
        "Оптимизируй на C++23 горячее вычислительное ядро инференса `mxfp4_block32_dot_candidate` "
        "(скалярное произведение блока из 32 весов OCP MXFP4_E2M1, упакованных в 16 байт с общим `block_scale`, "
        "на вектор активаций `const float* x32`). Устрани любые аллокации в куче, ветвления декодирования нибблов "
        "и бутылочное горлышко задержки одиночного FMA-аккумулятора, сохранив точную математическую эквивалентность E2M1."
    )
    chosen_resp = (
        f"<think>\n{champion.rationale_think}\n"
        f"Эволюционная верификация AlphaEvolve подтвердила ускорение ядра в {champion.speedup_vs_seed:.2f}x раза "
        f"({seed_prog.ns_per_call:.2f} ns -> {champion.ns_per_call:.2f} ns на вызов) при 100% прохождении ASan/UBSan и приватного Holdout-стенда.\n"
        f"</think>\n"
        f"```cpp\n{champion.cpp_kernel_code.strip()}\n```"
    )
    rejected_resp = (
        f"<think>\n{seed_prog.rationale_think}\n</think>\n"
        f"```cpp\n{seed_prog.cpp_kernel_code.strip()}\n```"
    )

    args.dataset_dir.mkdir(parents=True, exist_ok=True)
    sft_out = args.dataset_dir / "rsi_alphaevolve_sft.jsonl"
    dpo_out = args.dataset_dir / "rsi_alphaevolve_dpo.jsonl"

    sft_out.write_text(
        json.dumps(
            {
                "id": f"rsi_mxfp4_{champion.gen_id}",
                "source": "fable_alphaevolve_dream_rsi_loop",
                "license": "MIT",
                "speedup_x": round(champion.speedup_vs_seed, 2),
                "prompt": prompt,
                "response": chosen_resp,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    dpo_out.write_text(
        json.dumps(
            {
                "id": f"rsi_dpo_mxfp4_{champion.gen_id}",
                "source": "fable_alphaevolve_dream_rsi_loop",
                "prompt": prompt,
                "chosen": chosen_resp,
                "rejected": rejected_resp,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\n[RSI LOOP CLOSED] Чемпион `{champion.gen_id}` ({champion.speedup_vs_seed:.2f}x быстрее!) записан в датасет весов:")
    print(f"  • {sft_out}")
    print(f"  • {dpo_out}")


if __name__ == "__main__":
    main()
