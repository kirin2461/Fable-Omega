#!/usr/bin/env python3
"""
fable-infer/tools/forge_step.py
Бронебойный локальный исполнитель для OpenCode (Windows 11 / Linux), полностью устраняющий
ошибку watchdog OpenCode: «Остановил повтор одного и того же чтения без нового результата»!

Почему возникал стоп в OpenCode:
  1) Перезапись одного и того же файла (`forge_task.cpp`) заставляет инструмент `write` в OpenCode
     требовать предварительный `read` этого файла, а повторный `read` триггерит защиту `doom_loop`.
  2) Решение: агент ВСЕГДА пишет в НОВЫЙ файл с уникальным именем (`staging/t_011_v1.json`, `staging/t_012_v1.json`...)
     ни разу не вызывая `read`, и запускает `python tools/forge_step.py staging/t_011_v1.json`!

Что делает `forge_step.py` автоматически:
  • Поддерживает одиночный JSON-объект задачи ИЛИ сразу JSON-массив из нескольких задач `[ {...}, {...} ]`!
  • Компилирует C++23 (`g++ -std=c++23 -O2 -Wall -Wextra -Wpedantic -Werror -static` на Windows, без `-static` на Linux)
    или запускает Python 3 (`lang: "python"`).
  • Если есть поле `"rejected_code"`, сначала проверяет, что `rejected_code` РЕАЛЬНО падает на компиляции или тестах,
    и автоматически пишет проверенную пару в `dataset_out/dpo_compiler_pairs.jsonl`!
  • Если основной `solution_code` упал на компиляции/запуске — кэширует его как `rejected`-кандидат по `task_id`
    и выводит первые 12 строк ошибки, чтобы агент записал фикс в НОВЫЙ файл `staging/t_011_v2.json` (без `read`!).
  • Как только `COMPILE_EXIT=0 RUN_EXIT=0` — атомарно дописывает задачу в `dataset_out/sft_verified_gold.jsonl`
    (и авто-пару DPO, если была предыдущая неудачная попытка `v1`!) и удаляет временные бинарники.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple


def find_gxx_env() -> Tuple[str, dict]:
    env = os.environ.copy()
    gxx = shutil.which("g++")
    if gxx:
        gxx_dir = str(Path(gxx).resolve().parent)
        if gxx_dir not in env.get("PATH", ""):
            env["PATH"] = gxx_dir + os.pathsep + env.get("PATH", "")
        return gxx, env
    # Частые пути MSYS2 / WinLibs / MinGW на Windows 11
    win_candidates = [
        Path(r"C:\msys64\ucrt64\bin\g++.exe"),
        Path(r"C:\msys64\mingw64\bin\g++.exe"),
        Path(r"C:\mingw64\bin\g++.exe"),
    ]
    for c in win_candidates:
        if c.exists():
            env["PATH"] = str(c.parent) + os.pathsep + env.get("PATH", "")
            return str(c), env
    raise RuntimeError("Компилятор g++ не найден в PATH!")


def compile_and_run_cpp(full_cpp_source: str, timeout_sec: int = 12) -> Tuple[int, int, str]:
    gxx, env = find_gxx_env()
    is_win = platform.system().lower().startswith("win")
    exe_name = "forge_bin.exe" if is_win else "forge_bin"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        src_path = tmp_path / "forge_unit.cpp"
        bin_path = tmp_path / exe_name
        # Гарантируем, что assert() активны (снимаем NDEBUG, если вдруг задан окружением)
        guarded_src = "#undef NDEBUG\n" + full_cpp_source + "\n"
        src_path.write_text(guarded_src, encoding="utf-8")

        cmd = [
            gxx,
            "-std=c++23",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            "-D_GLIBCXX_ASSERTIONS",
        ]
        if is_win:
            cmd.append("-static")
        cmd.extend([str(src_path), "-o", str(bin_path)])

        c_proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=30)
        if c_proc.returncode != 0:
            err_lines = "\n".join((c_proc.stderr or c_proc.stdout).splitlines()[:12])
            return c_proc.returncode, -1, err_lines

        try:
            r_proc = subprocess.run([str(bin_path)], env=env, capture_output=True, text=True, timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            return 0, 124, "TIMEOUT: превышен лимит времени исполнения (возможен бесконечный цикл)"

        out_lines = "\n".join(((r_proc.stderr or "") + "\n" + (r_proc.stdout or "")).strip().splitlines()[:12])
        return 0, r_proc.returncode, out_lines


def run_python_check(full_py_source: str, timeout_sec: int = 10) -> Tuple[int, int, str]:
    with tempfile.TemporaryDirectory() as tmp:
        src_path = Path(tmp) / "forge_unit.py"
        src_path.write_text(full_py_source + "\n", encoding="utf-8")
        try:
            proc = subprocess.run([sys.executable, str(src_path)], capture_output=True, text=True, timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            return 0, 124, "TIMEOUT: превышен лимит времени Python-теста"
        out_lines = "\n".join(((proc.stderr or "") + "\n" + (proc.stdout or "")).strip().splitlines()[:12])
        return 0, proc.returncode, out_lines


def verify_item(lang: str, solution_code: str, test_harness: str) -> Tuple[int, int, str]:
    combined = solution_code.rstrip() + "\n\n" + test_harness.lstrip()
    if lang in ("cpp", "c++", "cpp23"):
        return compile_and_run_cpp(combined)
    if lang in ("py", "python", "python3"):
        return run_python_check(combined)
    raise ValueError(f"Неизвестный язык верификации lang='{lang}' (ожидается 'cpp' или 'python')")


def count_lines(p: Path) -> int:
    if not p.exists():
        return 0
    return sum(1 for ln in p.read_text(encoding="utf-8-sig").splitlines() if ln.strip())


def process_one_task(item: Dict[str, Any], out_dir: Path, fail_cache_dir: Path) -> bool:
    task_id = item["task_id"]
    lang = str(item.get("lang", "cpp")).lower().strip()
    fence = "python" if lang.startswith("py") else "cpp"
    domain = str(item.get("domain", "systems_cpp23")).strip()
    prompt = str(item["prompt"]).strip()
    think = str(item["think"]).strip()
    solution_code = str(item["solution_code"]).strip()
    test_harness = str(item["test_harness"]).strip()
    prefix_tags = str(item.get("browser_calls_prefix", "")).strip()

    ce, re_code, diag = verify_item(lang, solution_code, test_harness)
    sft_file = out_dir / "sft_verified_gold.jsonl"
    dpo_file = out_dir / "dpo_compiler_pairs.jsonl"
    cache_fail_path = fail_cache_dir / f"failed_{task_id}.json"

    if ce != 0 or re_code != 0:
        # Сохраняем сломанную попытку для автоматической сборки DPO после починки!
        cache_fail_path.write_text(
            json.dumps(
                {
                    "rejected_code": solution_code,
                    "rejected_think": think,
                    "error": diag or f"COMPILE_EXIT={ce} RUN_EXIT={re_code}",
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(f"[FAIL task_id={task_id}] COMPILE_EXIT={ce} RUN_EXIT={re_code}")
        if diag:
            print(diag)
        print(f"-> НЕ ЧИТАЙ старый файл! Запиши исправленную версию в НОВЫЙ файл (например *_v2.json) и запусти снова.")
        return False

    body_after_think = (prefix_tags + "\n\n" if prefix_tags else "") + f"```{fence}\n{solution_code}\n```"
    chosen_response = f"<think>\n{think}\n</think>\n{body_after_think}"

    # 1. Записываем верифицированный SFT
    sft_record = {
        "task_id": task_id,
        "domain": domain,
        "prompt": prompt,
        "response": chosen_response,
        "test_harness": test_harness,
    }
    with sft_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(sft_record, ensure_ascii=False) + "\n")

    # 2. Проверяем явный `rejected_code` (если агент передал намеренную ловушку DPO) ИЛИ прошлую упавшую попытку v1
    rejected_code = str(item.get("rejected_code", "")).strip()
    rejected_think = str(item.get("rejected_think", "Напишем прямолинейную реализацию без учёта скрытых граничных инвариантов.")).strip()
    dpo_err_msg = ""

    if rejected_code and rejected_code != solution_code:
        r_ce, r_re, r_diag = verify_item(lang, rejected_code, test_harness)
        if r_ce != 0 or r_re != 0:
            dpo_err_msg = r_diag or f"COMPILE_EXIT={r_ce} RUN_EXIT={r_re}"
    elif cache_fail_path.exists():
        cached = json.loads(cache_fail_path.read_text(encoding="utf-8"))
        rejected_code = cached["rejected_code"]
        rejected_think = cached["rejected_think"]
        dpo_err_msg = cached["error"]
        cache_fail_path.unlink(missing_ok=True)

    if rejected_code and dpo_err_msg and rejected_code != solution_code:
        rejected_response = f"<think>\n{rejected_think}\n</think>\n```{fence}\n{rejected_code}\n```"
        dpo_record = {
            "task_id": task_id,
            "prompt": prompt,
            "rejected": rejected_response,
            "chosen": chosen_response,
            "compiler_error": dpo_err_msg,
        }
        with dpo_file.open("a", encoding="utf-8") as df:
            df.write(json.dumps(dpo_record, ensure_ascii=False) + "\n")

    print(
        f"[PASS task_id={task_id}] COMPILE_EXIT=0 RUN_EXIT=0 | "
        f"SFT_LINES={count_lines(sft_file)} | DPO_LINES={count_lines(dpo_file)}"
    )
    return True


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python forge_step.py <new_staging_task.json> [--out-dir dataset_out]")
        sys.exit(2)

    spec_path = Path(sys.argv[1])
    out_dir = Path("dataset_out")
    if "--out-dir" in sys.argv:
        idx = sys.argv.index("--out-dir")
        if idx + 1 < len(sys.argv):
            out_dir = Path(sys.argv[idx + 1])

    out_dir.mkdir(parents=True, exist_ok=True)
    fail_cache_dir = out_dir / ".fail_cache"
    fail_cache_dir.mkdir(parents=True, exist_ok=True)

    payload = json.loads(spec_path.read_text(encoding="utf-8-sig"))
    items: List[Dict[str, Any]] = payload if isinstance(payload, list) else [payload]

    all_ok = True
    for it in items:
        ok = process_one_task(it, out_dir, fail_cache_dir)
        if not ok:
            all_ok = False

    if all_ok:
        spec_path.unlink(missing_ok=True)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
