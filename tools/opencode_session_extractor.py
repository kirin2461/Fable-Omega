#!/usr/bin/env python3
"""
fable-infer/tools/opencode_session_extractor.py
Парсер и очиститель JSON-сессий из CLI `opencode export <session_id> > session.json`
специально для обучения Fable-Omega без засорения весов ошибками и мусором.

Что делает конвейер:
  1. [ToS License Guard]   : Проверяет providerID/modelID сообщений. Пропускает только открытые
                             разрешительные модели (DeepSeek MIT, Qwen Apache-2.0, gpt-oss, локальные),
                             автоматически отсекая закрытые проприетарные API (Anthropic/OpenAI/Gemini).
  2. [Secret Scrubber]     : Вырезает случайно попавшие в терминал API-ключи (sk-..., ant-..., ghp_...).
  3. [Hindsight Folding]   : Не учит модель повторять чужие промахи! Если в сессии было:
                             Edit #1 -> Bash (exit=1, ошибка) -> Edit #2 -> Bash (exit=0, успех),
                             в SFT попадает ТОЛЬКО финальный чистый шаг, подтверждённый exit_code == 0!
  4. [Compiler DPO Pairs]  : Превращает пару (сломанный Edit #1 vs рабочий Edit #2) в бесценную
                             контрастную пару (rejected / chosen) для RL/DPO и правил щита SOAR+CLIPS!
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


BLOCKED_PROPRIETARY_PROVIDERS = ("anthropic", "claude", "openai-proprietary", "gemini", "vertex")
ALLOWED_OPEN_MARKERS = (
    "deepseek",
    "qwen",
    "gpt-oss",
    "llama",
    "mistral",
    "glm",
    "kimi",
    "ollama",
    "vllm",
    "local",
    "fable",
)

SECRET_REGEXES = (
    (re.compile(r"sk-ant-[A-Za-z0-9\-_]{12,}"), "<REDACTED_ANTHROPIC_KEY>"),
    (re.compile(r"sk-[A-Za-z0-9\-_]{16,}"), "<REDACTED_API_KEY>"),
    (re.compile(r"ghp_[A-Za-z0-9]{20,}"), "<REDACTED_GITHUB_TOKEN>"),
    (re.compile(r"(?i)(api[_-]?key|token|password|secret)\s*[:=]\s*['\"][^'\"]{8,}['\"]"), r"\1='<REDACTED>'"),
)


def scrub_secrets(text: str) -> str:
    out = text
    for rgx, repl in SECRET_REGEXES:
        out = rgx.sub(repl, out)
    return out


def is_open_license_message(msg: Dict[str, Any]) -> Tuple[bool, str]:
    provider = str(msg.get("providerID", msg.get("provider", ""))).lower()
    model = str(msg.get("modelID", msg.get("model", ""))).lower()
    tag = f"{provider}/{model}".strip("/")

    if any(b in provider or b in model for b in BLOCKED_PROPRIETARY_PROVIDERS):
        if "gpt-oss" not in model:
            return False, f"Проприетарная модель '{tag}' (отклонено для соблюдения ToS и защиты от summarized-thinking)"

    if not tag or any(ok in tag for ok in ALLOWED_OPEN_MARKERS):
        return True, tag or "local/open"

    return False, f"Неизвестная лицензия модели '{tag}' (пропущено по белому списку)"


@dataclass
class AttemptStep:
    reasoning: str
    patch_text: str
    bash_cmd: str
    exit_code: int
    compiler_output: str


@dataclass
class ExtractedArtifacts:
    sft_gold: List[Dict[str, Any]]
    dpo_pairs: List[Dict[str, Any]]
    soar_rules: List[Dict[str, Any]]
    stats: Dict[str, int]


def parse_opencode_session(session_obj: Dict[str, Any]) -> ExtractedArtifacts:
    messages: List[Dict[str, Any]] = session_obj.get("messages", [])
    sft_gold: List[Dict[str, Any]] = []
    dpo_pairs: List[Dict[str, Any]] = []
    soar_rules: List[Dict[str, Any]] = []
    stats = {
        "total_assistant_turns": 0,
        "skipped_proprietary_tos": 0,
        "skipped_unverified_or_undone": 0,
        "sft_verified_gold": 0,
        "dpo_contrastive_pairs": 0,
    }

    current_user_task = ""
    attempts_for_task: List[AttemptStep] = []

    def flush_task_attempts(task_prompt: str, steps: List[AttemptStep]) -> None:
        if not task_prompt or not steps:
            return
        # Ищем последний шаг, подтверждённый успешной сборкой/тестом (exit_code == 0)!
        passing = [s for s in steps if s.exit_code == 0 and s.patch_text.strip()]
        failing = [s for s in steps if s.exit_code != 0 and s.patch_text.strip()]

        if not passing:
            stats["skipped_unverified_or_undone"] += len(steps)
            return

        winner = passing[-1]
        clean_response = f"<think>{scrub_secrets(winner.reasoning)}</think>\n{scrub_secrets(winner.patch_text)}"
        sft_gold.append(
            {
                "prompt": scrub_secrets(task_prompt),
                "response": clean_response,
                "verified_by_cmd": scrub_secrets(winner.bash_cmd),
            }
        )
        stats["sft_verified_gold"] += 1

        # Все предшествующие неудачные попытки на этой же задаче становятся идеальными негативами для DPO и щита CLIPS!
        for bad in failing:
            dpo_pairs.append(
                {
                    "prompt": scrub_secrets(task_prompt),
                    "chosen": clean_response,
                    "rejected": f"<think>{scrub_secrets(bad.reasoning)}</think>\n{scrub_secrets(bad.patch_text)}",
                    "compiler_diagnostic": scrub_secrets(bad.compiler_output[:500]),
                }
            )
            soar_rules.append(
                {
                    "trigger_error": scrub_secrets(bad.compiler_output.splitlines()[0] if bad.compiler_output else "build_fail"),
                    "bad_fragment": scrub_secrets(bad.patch_text[:240]),
                    "verified_fix": scrub_secrets(winner.patch_text[:240]),
                }
            )
            stats["dpo_contrastive_pairs"] += 1

    for msg in messages:
        role = msg.get("role", "")
        if msg.get("reverted") is True or msg.get("type") in ("compaction", "undo"):
            stats["skipped_unverified_or_undone"] += 1
            continue

        if role == "user":
            flush_task_attempts(current_user_task, attempts_for_task)
            attempts_for_task = []
            parts = msg.get("parts", [])
            if isinstance(parts, list):
                current_user_task = "\n".join(p.get("text", "") for p in parts if p.get("type") == "text").strip()
            else:
                current_user_task = str(msg.get("content", "")).strip()
            continue

        if role == "assistant":
            stats["total_assistant_turns"] += 1
            allowed, _reason = is_open_license_message(msg)
            if not allowed:
                stats["skipped_proprietary_tos"] += 1
                continue

            parts = msg.get("parts", [])
            reasoning_chunks: List[str] = []
            patch_chunks: List[str] = []
            bash_cmd = ""
            exit_code = -1
            compiler_out = ""

            for p in parts:
                ptype = p.get("type", "")
                if ptype == "reasoning":
                    reasoning_chunks.append(p.get("text", ""))
                elif ptype == "text":
                    patch_chunks.append(p.get("text", ""))
                elif ptype == "tool":
                    tname = p.get("tool", p.get("name", ""))
                    state = p.get("state", {})
                    inp = state.get("input", p.get("input", {}))
                    out = str(state.get("output", p.get("output", "")))
                    if tname in ("edit", "write", "patch"):
                        new_str = inp.get("newString", inp.get("content", ""))
                        if new_str:
                            patch_chunks.append(f"```cpp\n{new_str}\n```")
                    elif tname == "bash":
                        bash_cmd = str(inp.get("command", ""))
                        exit_code = int(state.get("exitCode", p.get("exitCode", 0)))
                        compiler_out = out

            if exit_code != -1:
                attempts_for_task.append(
                    AttemptStep(
                        reasoning="\n".join(reasoning_chunks).strip(),
                        patch_text="\n".join(patch_chunks).strip(),
                        bash_cmd=bash_cmd,
                        exit_code=exit_code,
                        compiler_output=compiler_out.strip(),
                    )
                )

    flush_task_attempts(current_user_task, attempts_for_task)
    return ExtractedArtifacts(sft_gold=sft_gold, dpo_pairs=dpo_pairs, soar_rules=soar_rules, stats=stats)


def run_self_test() -> None:
    print("╔══════════════════════════════════════════════════════════════════════════════╗")
    print("║  OpenCode Session Extractor — Схлопывание ошибок и экстракция DPO + SOAR     ║")
    print("╚══════════════════════════════════════════════════════════════════════════════╝")

    mock_opencode_export = {
        "id": "ses_demo_001",
        "messages": [
            # Секция 1: сессия с закрытой моделью (должна быть автоматически заблокирована ToS-фильтром!)
            {"role": "user", "parts": [{"type": "text", "text": "Напиши быстрый парсер"}]},
            {
                "role": "assistant",
                "providerID": "anthropic",
                "modelID": "claude-opus-4-6",
                "parts": [{"type": "text", "text": "Пропускается по фильтру ToS"}],
            },
            # Секция 2: реальная рабочая сессия на открытом DeepSeek-R1 (MIT License!) с ошибкой на шаге 1 и фиксом на шаге 2
            {
                "role": "user",
                "parts": [{"type": "text", "text": "Исправь аллокатор буфера GPU без утечек памяти (ключ теста sk-secret1234567890abcdef)"}],
            },
            {
                "role": "assistant",
                "providerID": "openrouter",
                "modelID": "deepseek/deepseek-r1",
                "parts": [
                    {"type": "reasoning", "text": "Попробуем вернуть сырой указатель после std::move."},
                    {"type": "tool", "tool": "edit", "state": {"input": {"newString": "return *raw_ptr;"}}},
                    {
                        "type": "tool",
                        "tool": "bash",
                        "state": {
                            "input": {"command": "g++ -Werror -fsanitize=address test.cpp && ./a.out"},
                            "exitCode": 1,
                            "output": "error: pointer 'raw_ptr' used after 'std::move' [-Werror=use-after-move]",
                        },
                    },
                ],
            },
            {
                "role": "assistant",
                "providerID": "openrouter",
                "modelID": "deepseek/deepseek-r1",
                "parts": [
                    {"type": "reasoning", "text": "Компилятор поймал use-after-move: после перемещения владеет safe_ptr, возвращаем safe_ptr.get()."},
                    {"type": "tool", "tool": "edit", "state": {"input": {"newString": "return safe_ptr.get();"}}},
                    {
                        "type": "tool",
                        "tool": "bash",
                        "state": {
                            "input": {"command": "g++ -Werror -fsanitize=address test.cpp && ./a.out"},
                            "exitCode": 0,
                            "output": "All tests passed",
                        },
                    },
                ],
            },
        ],
    }

    art = parse_opencode_session(mock_opencode_export)
    print(f"  • Всего реплик ассистента в JSON : {art.stats['total_assistant_turns']}")
    print(f"  • Отклонено ToS-фильтром (закрытые API): {art.stats['skipped_proprietary_tos']}")
    print(f"  • Чистых SFT-решений (exit_code==0): {art.stats['sft_verified_gold']} (ошибочный шаг #1 НЕ попал в SFT!)")
    print(f"  • Контрастных пар DPO (баг -> фикс): {art.stats['dpo_contrastive_pairs']}")
    print(f"  • Заготовок правил для CLIPS/SOAR  : {len(art.soar_rules)}")
    print(f"  • Проверка очистки секретов        : {art.sft_gold[0]['prompt']}")
    print(f"  • Извлечённый триггер щита CLIPS   : {art.soar_rules[0]['trigger_error']}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract verified SFT, DPO, and SOAR rules from OpenCode JSON exports")
    ap.add_argument("--self-test", action="store_true", help="Запустить самотест парсера OpenCode")
    ap.add_argument("--input-json", type=Path, help="Путь к файлу opencode export session.json")
    ap.add_argument("--out-dir", type=Path, help="Папка для сохранения sft_gold.jsonl, dpo_pairs.jsonl, soar_rules.jsonl")
    args = ap.parse_args()

    if args.self_test or not args.input_json:
        run_self_test()
        return

    data = json.loads(args.input_json.read_text(encoding="utf-8"))
    art = parse_opencode_session(data)
    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "sft_gold.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in art.sft_gold) + ("\n" if art.sft_gold else ""),
            encoding="utf-8",
        )
        (args.out_dir / "dpo_pairs.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in art.dpo_pairs) + ("\n" if art.dpo_pairs else ""),
            encoding="utf-8",
        )
        (args.out_dir / "soar_rules.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in art.soar_rules) + ("\n" if art.soar_rules else ""),
            encoding="utf-8",
        )
        print(f"[OK] Результаты сохранены в '{args.out_dir}': {art.stats}")


if __name__ == "__main__":
    main()
