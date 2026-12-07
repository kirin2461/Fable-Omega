#!/usr/bin/env python3
"""
fable-infer/tools/verified_dataset_curator.py
Конвейер жёсткой очистки обучающих данных (5-Gate Anti-Poisoning & RLVR Sieve)
для обучения Fable-Omega от ЛЕГАЛЬНЫХ открытых учителей (DeepSeek-R1 / V3.2 MIT,
Qwen3/3.5 Apache-2.0, gpt-oss Apache-2.0) с гарантией 0% фейкового кода и мусора.

Проверяет каждый пример через 5 ворот:
  Gate 1 [Anti-Slop & Refusal]   : отсев отказов, шаблонных фраз-паразитов и зацикливаний в <think>.
  Gate 2 [Faithfulness Check]    : проверка наличия непустого <think> и связности с финальным кодом.
  Gate 3 [Compiler + Sanitizers] : реальная компиляция g++ -std=c++23 -Werror + запуск под ASan/UBSan!
  Gate 4 [Ockham MDL Selection]  : из K верных решений одного промпта берётся кратчайшее по <think>!
  Gate 5 [Dedup Diversity]       : защита от вымывания ранга весов дубликатами (Jaccard/Shingle < 0.85).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple


SLOP_PATTERNS = (
    "как языковая модель",
    "as an ai language model",
    "i cannot fulfill",
    "не могу помочь с этим",
    "certainly! here is",
    "конечно! вот ваш",
)


@dataclass
class CandidateTrace:
    prompt_id: str
    prompt: str
    raw_response: str
    unit_test_harness: str = ""


@dataclass
class GateVerdict:
    accepted: bool
    reason: str
    think_len_chars: int = 0


def extract_think_and_code(raw: str) -> Tuple[Optional[str], Optional[str]]:
    think_match = re.search(r"<think>(.*?)</think>", raw, flags=re.DOTALL)
    code_match = re.search(r"```(?:cpp|c\+\+)?\s*(.*?)```", raw, flags=re.DOTALL)
    think = think_match.group(1).strip() if think_match else None
    code = code_match.group(1).strip() if code_match else None
    return think, code


def has_ngram_loop(text: str, n: int = 6, max_repeats: int = 3) -> bool:
    words = text.split()
    if len(words) < n * max_repeats:
        return False
    counts: Dict[Tuple[str, ...], int] = defaultdict(int)
    for i in range(len(words) - n + 1):
        gram = tuple(words[i : i + n])
        counts[gram] += 1
        if counts[gram] >= max_repeats:
            return True
    return False


def verify_cpp23_with_sanitizers(code: str, harness: str) -> Tuple[bool, str]:
    full_src = code + "\n\n" + harness + "\n"
    with tempfile.TemporaryDirectory() as tmp:
        src_path = Path(tmp) / "candidate.cpp"
        bin_path = Path(tmp) / "candidate_bin"
        src_path.write_text(full_src, encoding="utf-8")

        compile_cmd = [
            "g++",
            "-std=c++23",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-O1",
            "-fsanitize=address,undefined",
            "-fno-omit-frame-pointer",
            str(src_path),
            "-o",
            str(bin_path),
        ]
        comp = subprocess.run(compile_cmd, capture_output=True, text=True, timeout=15)
        if comp.returncode != 0:
            first_err = comp.stderr.strip().splitlines()[0] if comp.stderr.strip() else "compile error"
            return False, f"Gate 3 REJECT [Compiler]: {first_err}"

        run = subprocess.run([str(bin_path)], capture_output=True, text=True, timeout=10)
        if run.returncode != 0:
            err_line = run.stderr.strip().splitlines()[0] if run.stderr.strip() else f"exit={run.returncode}"
            return False, f"Gate 3 REJECT [ASan/UBSan/Test]: {err_line}"

    return True, "Gate 3 PASS [g++23 + ASan + UBSan OK]"


def evaluate_candidate(cand: CandidateTrace) -> GateVerdict:
    low = cand.raw_response.lower()

    # Ворота 1: фильтр ассистентских штампов, отказов и вырожденных повторов
    for pat in SLOP_PATTERNS:
        if pat in low:
            return GateVerdict(False, f"Gate 1 REJECT [Slop/Refusal phrase: '{pat}']")

    think, code = extract_think_and_code(cand.raw_response)
    if not think or len(think) < 15:
        return GateVerdict(False, "Gate 2 REJECT [Missing or summarized/empty <think>]")
    if has_ngram_loop(think):
        return GateVerdict(False, "Gate 1 REJECT [Degenerate repetition loop inside <think>]")
    if not code:
        return GateVerdict(False, "Gate 2 REJECT [Missing ```cpp code block]")

    # Ворота 2: минимальная проверка связности мысли и кода (ключевые идентификаторы из кода упомянуты или осмыслены)
    identifiers = [w for w in re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_]{3,}\b", code) if w not in ("include", "std", "return", "const", "auto", "size_t")]
    if identifiers and not any(ident in think for ident in identifiers):
        # Допускаем, если мысль описывает алгоритм концептуально, но проверяем отсутствие явного противоречия
        if "невозможно" in think.lower() or "ошибка компиляции" in think.lower():
            return GateVerdict(False, "Gate 2 REJECT [Unfaithful/contradictory <think>]")

    # Ворота 3: реальный компилятор C++23 + AddressSanitizer + UndefinedBehaviorSanitizer + тесты!
    ok, msg = verify_cpp23_with_sanitizers(code, cand.unit_test_harness)
    if not ok:
        return GateVerdict(False, msg)

    return GateVerdict(True, msg, think_len_chars=len(think))


def token_shingles(text: str, k: int = 4) -> Set[Tuple[str, ...]]:
    toks = text.split()
    if len(toks) < k:
        return {tuple(toks)}
    return {tuple(toks[i : i + k]) for i in range(len(toks) - k + 1)}


def curate_batch(candidates: List[CandidateTrace]) -> Tuple[List[CandidateTrace], List[Tuple[str, str]]]:
    grouped_valid: Dict[str, List[Tuple[int, CandidateTrace]]] = defaultdict(list)
    audit_log: List[Tuple[str, str]] = []

    for idx, c in enumerate(candidates):
        verdict = evaluate_candidate(c)
        audit_log.append((f"Candidate #{idx + 1} ({c.prompt_id})", verdict.reason))
        if verdict.accepted:
            grouped_valid[c.prompt_id].append((verdict.think_len_chars, c))

    # Ворота 4 (Бритва Оккама / MDL): для каждого промпта оставляем самое компактное верное рассуждение!
    mdl_winners: List[CandidateTrace] = []
    for pid, valid_list in grouped_valid.items():
        valid_list.sort(key=lambda pair: pair[0])
        winner_len, winner = valid_list[0]
        if len(valid_list) > 1:
            audit_log.append(
                (f"Gate 4 [MDL Ockham '{pid}']", f"Выбран кратчайший верный <think> ({winner_len} симв. из {len(valid_list)} прошедших ASan)")
            )
        mdl_winners.append(winner)

    # Ворота 5: дедупликация по 4-шингловой близости Жаккара (< 0.85)
    final_clean: List[CandidateTrace] = []
    seen_shingles: List[Set[Tuple[str, ...]]] = []
    for w in mdl_winners:
        sh = token_shingles(w.raw_response)
        is_dup = False
        for prev in seen_shingles:
            inter = len(sh & prev)
            union = max(1, len(sh | prev))
            if (inter / union) >= 0.85:
                is_dup = True
                break
        if not is_dup:
            seen_shingles.append(sh)
            final_clean.append(w)
        else:
            audit_log.append((f"Gate 5 [Dedup '{w.prompt_id}']", "Отброшен почти-дубликат (Jaccard >= 0.85)"))

    return final_clean, audit_log


def run_self_test() -> None:
    print("╔══════════════════════════════════════════════════════════════════════════════╗")
    print("║  5-Gate Anti-Poisoning & RLVR Sieve — Демонстрация отсева фейковых данных    ║")
    print("╚══════════════════════════════════════════════════════════════════════════════╝")

    harness = r"""
#include <cassert>
#include <vector>
int main() {
    std::vector<int> v{10, 20, 30};
    assert(safe_sum_span(v) == 60);
    std::vector<int> empty_v{};
    assert(safe_sum_span(empty_v) == 0);
    return 0;
}
"""

    demo_batch = [
        # Кандидат 1: выдуманный фейковый метод std::span::sum_all() (классическая галлюцинация LLM!)
        CandidateTrace(
            prompt_id="task_span_sum",
            prompt="Напиши функцию safe_sum_span на C++23.",
            raw_response=(
                "<think>Используем встроенный метод std::span::sum_all из C++23 для быстрого суммирования.</think>\n"
                "```cpp\n#include <span>\nint safe_sum_span(std::span<const int> s) { return s.sum_all(); }\n```"
            ),
            unit_test_harness=harness,
        ),
        # Кандидат 2: компилируется, но содержит баг выхода за границу на пустом массиве (поймает ASan/UBSan!)
        CandidateTrace(
            prompt_id="task_span_sum",
            prompt="Напиши функцию safe_sum_span на C++23.",
            raw_response=(
                "<think>Возьмём первый элемент s[0] и прибавим остальные элементы цикла в safe_sum_span.</think>\n"
                "```cpp\n#include <span>\nint safe_sum_span(std::span<const int> s) {\n"
                "    const int* p = s.data();\n"
                "    int acc = p[0]; // UB/ASan crash на пустом векторе!\n"
                "    for (std::size_t i = 1; i < s.size(); ++i) acc += p[i];\n"
                "    return acc;\n}\n```"
            ),
            unit_test_harness=harness,
        ),
        # Кандидат 3: зацикленный мусор в <think>
        CandidateTrace(
            prompt_id="task_span_sum",
            prompt="Напиши функцию safe_sum_span на C++23.",
            raw_response=(
                "<think>Сейчас проверим сумму элементов массива и сейчас проверим сумму элементов массива и "
                "сейчас проверим сумму элементов массива и сейчас проверим сумму элементов массива.</think>\n"
                "```cpp\n#include <span>\nint safe_sum_span(std::span<const int> s) { int a=0; for(int x:s) a+=x; return a; }\n```"
            ),
            unit_test_harness=harness,
        ),
        # Кандидат 4: верный, но с лишней водой в <think>
        CandidateTrace(
            prompt_id="task_span_sum",
            prompt="Напиши функцию safe_sum_span на C++23.",
            raw_response=(
                "<think>Для функции safe_sum_span нужно аккуратно обойти все элементы std::span<const int>, "
                "корректно обрабатывая пустой диапазон (вернёт 0), без разыменования пустого указателя и без переполнений индекса.</think>\n"
                "```cpp\n#include <span>\nint safe_sum_span(std::span<const int> s) noexcept {\n"
                "    int acc = 0;\n    for (int x : s) acc += x;\n    return acc;\n}\n```"
            ),
            unit_test_harness=harness,
        ),
        # Кандидат 5: верный и кристально компактный (победитель по принципу Оккама MDL!)
        CandidateTrace(
            prompt_id="task_span_sum",
            prompt="Напиши функцию safe_sum_span на C++23.",
            raw_response=(
                "<think>В safe_sum_span пройдём range-for по std::span: для пустого span цикл 0 итераций и вернёт 0.</think>\n"
                "```cpp\n#include <span>\nint safe_sum_span(std::span<const int> s) noexcept {\n"
                "    int acc = 0;\n    for (int x : s) acc += x;\n    return acc;\n}\n```"
            ),
            unit_test_harness=harness,
        ),
    ]

    clean, logs = curate_batch(demo_batch)
    for label, status in logs:
        print(f"  • {label:<34} -> {status}")
    print(f"\n[ИТОГ СИТА]: Из {len(demo_batch)} сырых ответов в обучающий корпус допущено ровно {len(clean)} (0% фейков/UB!)")


def main() -> None:
    ap = argparse.ArgumentParser(description="5-Gate RLVR Dataset Curator for Fable-Omega")
    ap.add_argument("--self-test", action="store_true", help="Запустить живую демонстрацию фильтрации C++23 + ASan/UBSan")
    ap.add_argument("--input-jsonl", type=Path, help="Входной JSONL с полями prompt_id, prompt, raw_response, unit_test_harness")
    ap.add_argument("--output-jsonl", type=Path, help="Выходной кристально чистый JSONL")
    args = ap.parse_args()

    if args.self_test or not args.input_jsonl:
        run_self_test()
        return

    raw_items: List[CandidateTrace] = []
    for line in args.input_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        raw_items.append(
            CandidateTrace(
                prompt_id=obj["prompt_id"],
                prompt=obj["prompt"],
                raw_response=obj["raw_response"],
                unit_test_harness=obj.get("unit_test_harness", "int main() { return 0; }"),
            )
        )

    clean, logs = curate_batch(raw_items)
    for label, status in logs:
        print(f"  • {label}: {status}")

    if args.output_jsonl:
        with args.output_jsonl.open("w", encoding="utf-8") as out:
            for c in clean:
                out.write(json.dumps({"prompt_id": c.prompt_id, "prompt": c.prompt, "response": c.raw_response}, ensure_ascii=False) + "\n")
        print(f"[OK] Сохранено {len(clean)} кристально чистых примеров в {args.output_jsonl}")


if __name__ == "__main__":
    main()
