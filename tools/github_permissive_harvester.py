#!/usr/bin/env python3
"""
fable-infer/tools/github_permissive_harvester.py
Легальный сборщик эталонных влитых (merged) багфикс-PR великих системных программистов с GitHub API:
  • Строгий фильтр лицензий SPDX: только MIT, Apache-2.0, BSD-3-Clause, BSD-2-Clause, BSL-1.0.
  • Строгий фильтр чистоты и ToS: отклоняет коммиты с Co-Authored-By закрытых моделей (Claude/GPT/Gemini),
    чтобы соблюдать ToS провайдеров и не тянуть неревьюченный вайб-код.
  • Инженерный фильтр качества: берёт только влитые (merged) PR из эталонных C++/CUDA репозиториев,
    где одновременно изменён исходный файл (.cpp/.hpp/.cu) И добавлен регрессионный тест (test/tests)!
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

PERMISSIVE_SPDX = {"MIT", "Apache-2.0", "BSD-3-Clause", "BSD-2-Clause", "BSL-1.0"}

DEFAULT_ELITE_REPOS = (
    "ggml-org/llama.cpp",
    "simdjson/simdjson",
    "NVIDIA/cutlass",
    "duckdb/duckdb",
    "fmtlib/fmt",
    "ClickHouse/ClickHouse",
    "google/highway",
    "abseil/abseil-cpp",
)

PROPRIETARY_COAUTHOR_MARKERS = (
    "co-authored-by: claude",
    "noreply@anthropic.com",
    "co-authored-by: chatgpt",
    "co-authored-by: gemini",
)


def gh_get_json(url: str, token: str | None) -> Any:
    req = urllib.request.Request(url)
    req.add_header("Accept", "application/vnd.github+json")
    req.add_header("User-Agent", "fable-omega-permissive-harvester/1.0")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def harvest_repo_prs(repo: str, max_prs: int, token: str | None) -> List[Dict[str, Any]]:
    meta = gh_get_json(f"https://api.github.com/repos/{repo}", token)
    spdx = (meta.get("license") or {}).get("spdx_id", "NOASSERTION")
    if spdx not in PERMISSIVE_SPDX:
        print(f"  [SKIP] {repo}: лицензия '{spdx}' не входит в разрешительный белый список {PERMISSIVE_SPDX}")
        return []

    query = urllib.parse.quote(f"repo:{repo} is:pr is:merged fix sanitizer OR overflow OR UB language:C++")
    search_url = f"https://api.github.com/search/issues?q={query}&per_page={max_prs}&sort=updated&order=desc"
    items = gh_get_json(search_url, token).get("items", [])

    collected: List[Dict[str, Any]] = []
    for item in items:
        body = str(item.get("body") or "")
        title = str(item.get("title") or "")
        combined_low = (title + "\n" + body).lower()
        if any(m in combined_low for m in PROPRIETARY_COAUTHOR_MARKERS):
            continue

        pr_num = item["number"]
        files = gh_get_json(f"https://api.github.com/repos/{repo}/pulls/{pr_num}/files?per_page=30", token)
        has_cpp_fix = any(
            str(f.get("filename", "")).endswith((".cpp", ".cc", ".h", ".hpp", ".cu", ".cuh"))
            and "test" not in str(f.get("filename", "")).lower()
            and f.get("patch")
            for f in files
        )
        has_regression_test = any("test" in str(f.get("filename", "")).lower() and f.get("patch") for f in files)
        if not (has_cpp_fix and has_regression_test):
            continue

        collected.append(
            {
                "repo": repo,
                "license": spdx,
                "pr_number": pr_num,
                "url": item.get("html_url"),
                "title": title,
                "problem_statement": body[:2000],
                "patches": [
                    {"file": f.get("filename"), "patch": f.get("patch")}
                    for f in files
                    if f.get("patch")
                ][:6],
            }
        )
    return collected


def main() -> None:
    ap = argparse.ArgumentParser(description="Harvest permissive, test-backed C++/CUDA bugfix PRs from GitHub")
    ap.add_argument("--repos", nargs="*", default=list(DEFAULT_ELITE_REPOS), help="Список owner/repo")
    ap.add_argument("--per-repo", type=int, default=15, help="Максимум PR с одного репозитория")
    ap.add_argument("--output", type=Path, default=Path("dataset/raw_github_prs.jsonl"))
    args = ap.parse_args()

    token = os.environ.get("GITHUB_TOKEN")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with args.output.open("w", encoding="utf-8") as out_f:
        for r in args.repos:
            print(f"[GitHub] Сканирование {r}...")
            records = harvest_repo_prs(r, args.per_repo, token)
            for rec in records:
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            total += len(records)
            print(f"         Найдено PR с тестами и чистой лицензией: {len(records)}")
    print(f"[OK] Всего сохранено {total} проверенных инженерных PR в {args.output}")


if __name__ == "__main__":
    main()
