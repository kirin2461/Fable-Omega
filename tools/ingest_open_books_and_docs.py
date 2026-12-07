#!/usr/bin/env python3
"""
fable-infer/tools/ingest_open_books_and_docs.py
Автоматический загрузчик и упаковщик легальных открытых системных томов (ОС, сети, архитектура, распределённые системы)
и официальной документации разных языков программирования в 30%-ный Replay Mix (`dataset/replay_foundations_cpt.jsonl`).

Все источники распространяются под открытыми лицензиями (BSD-3-Clause, MIT, Apache-2.0, CC BY 4.0, 0BSD):
  1. MINIX 3 (Эндрю Таненбаум и команда VU Amsterdam) — BSD-3-Clause (Stichting-MINIX-Research-Foundation/minix)
  2. MIT xv6 Operating Systems Book (Cox, Kaashoek, Morris) — MIT (mit-pdos/xv6-riscv-book)
  3. Computer Networks: A Systems Approach (Peterson & Davie) — CC BY 4.0 (SystemsApproach/book)
  4. Operating Systems: Three Easy Pieces (Arpaci-Dusseau code & homework specs) — BSD/MIT (remzi-arpacidusseau/ostep-code)
  5. C++ Core Guidelines (Страуструп & Саттер) — MIT (isocpp/CppCoreGuidelines)
  6. The Rust Programming Language & The Rustonomicon — MIT / Apache-2.0 (rust-lang/book, rust-lang/nomicon)
  7. Go Language Spec, Memory Model & Effective Go — BSD-3-Clause (golang/go /doc via sparse-checkout)
  8. Python 3 Language Reference — 0BSD / PSF (python/cpython /Doc/reference via sparse-checkout)
  9. TypeScript Handbook — MIT (microsoft/TypeScript-Website /packages/documentation/copy/en/handbook-v2)
 10. Zig Language Reference — MIT (ziglang/zig /doc via sparse-checkout)
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List


@dataclass
class OpenKnowledgeSource:
    slug: str
    language_or_domain: str
    license_spdx: str
    git_url: str
    subdir: str = ""
    extensions: tuple[str, ...] = (".md", ".rst", ".txt")
    sparse: bool = False


OPEN_CATALOG: tuple[OpenKnowledgeSource, ...] = (
    OpenKnowledgeSource(
        slug="minix3_tanenbaum_os",
        language_or_domain="os_microkernel_minix3",
        license_spdx="BSD-3-Clause",
        git_url="https://github.com/Stichting-MINIX-Research-Foundation/minix.git",
        subdir="minix",
        extensions=(".md", ".txt", ".c", ".h"),
        sparse=True,
    ),
    OpenKnowledgeSource(
        slug="mit_xv6_os_book",
        language_or_domain="os_kernel_xv6",
        license_spdx="MIT",
        git_url="https://github.com/mit-pdos/xv6-riscv-book.git",
        subdir="",
        extensions=(".tex",),
    ),
    OpenKnowledgeSource(
        slug="systems_approach_networks",
        language_or_domain="computer_networks",
        license_spdx="CC-BY-4.0",
        git_url="https://github.com/SystemsApproach/book.git",
        subdir="",
        extensions=(".rst",),
    ),
    OpenKnowledgeSource(
        slug="cpp_core_guidelines",
        language_or_domain="cpp23",
        license_spdx="MIT",
        git_url="https://github.com/isocpp/CppCoreGuidelines.git",
        subdir="",
        extensions=(".md",),
    ),
    OpenKnowledgeSource(
        slug="rust_book",
        language_or_domain="rust",
        license_spdx="MIT OR Apache-2.0",
        git_url="https://github.com/rust-lang/book.git",
        subdir="src",
        extensions=(".md",),
    ),
    OpenKnowledgeSource(
        slug="rust_nomicon",
        language_or_domain="rust_unsafe_nomicon",
        license_spdx="MIT OR Apache-2.0",
        git_url="https://github.com/rust-lang/nomicon.git",
        subdir="src",
        extensions=(".md",),
    ),
    OpenKnowledgeSource(
        slug="go_official_docs",
        language_or_domain="golang",
        license_spdx="BSD-3-Clause",
        git_url="https://github.com/golang/go.git",
        subdir="doc",
        extensions=(".md", ".html", ".txt"),
        sparse=True,
    ),
    OpenKnowledgeSource(
        slug="python3_language_ref",
        language_or_domain="python3",
        license_spdx="0BSD / PSF-2.0",
        git_url="https://github.com/python/cpython.git",
        subdir="Doc/reference",
        extensions=(".rst",),
        sparse=True,
    ),
    OpenKnowledgeSource(
        slug="typescript_handbook",
        language_or_domain="typescript",
        license_spdx="MIT",
        git_url="https://github.com/microsoft/TypeScript-Website.git",
        subdir="packages/documentation/copy/en/handbook-v2",
        extensions=(".md",),
        sparse=True,
    ),
    OpenKnowledgeSource(
        slug="zig_lang_docs",
        language_or_domain="zig",
        license_spdx="MIT",
        git_url="https://github.com/ziglang/zig.git",
        subdir="doc",
        extensions=(".zig", ".md"),
        sparse=True,
    ),
    OpenKnowledgeSource(
        slug="nodejs_official_api_docs",
        language_or_domain="javascript_nodejs",
        license_spdx="MIT",
        git_url="https://github.com/nodejs/node.git",
        subdir="doc/api",
        extensions=(".md",),
        sparse=True,
    ),
    OpenKnowledgeSource(
        slug="llvm_langref_and_docs",
        language_or_domain="llvm_ir_compilers",
        license_spdx="Apache-2.0 WITH LLVM-exception",
        git_url="https://github.com/llvm/llvm-project.git",
        subdir="llvm/docs",
        extensions=(".rst", ".md"),
        sparse=True,
    ),
)


def clean_markup(raw_text: str, ext: str) -> str:
    text = re.sub(r"<!--.*?-->", "", raw_text, flags=re.DOTALL)
    if ext == ".html":
        # Убираем навигационную HTML-обвязку, сохраняя заголовки и блоки <pre><code>
        text = re.sub(r"<pre[^>]*><code[^>]*>", "\n```\n", text, flags=re.IGNORECASE)
        text = re.sub(r"</code></pre>", "\n```\n", text, flags=re.IGNORECASE)
        text = re.sub(r"<pre[^>]*>", "\n```\n", text, flags=re.IGNORECASE)
        text = re.sub(r"</pre>", "\n```\n", text, flags=re.IGNORECASE)
        text = re.sub(r"<h[1-4][^>]*>(.*?)</h[1-4]>", r"\n## \1\n", text, flags=re.IGNORECASE | re.DOTALL)
        text = re.sub(r"<[^>]+>", "", text)
        text = (
            text.replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&amp;", "&")
            .replace("&quot;", '"')
        )
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


def split_into_semantic_chunks(raw_text: str, ext: str = ".md", min_chars: int = 700, max_chars: int = 4600) -> List[str]:
    """Режет главы книг и спецификации языков по секциям, гарантированно сохраняя блоки кода целостными."""
    text = clean_markup(raw_text, ext)
    if len(text) < min_chars:
        return []

    lines = text.splitlines(keepends=True)
    chunks: List[str] = []
    buf: List[str] = []
    buf_len = 0
    in_code_fence = False

    for line in lines:
        if line.lstrip().startswith("```"):
            in_code_fence = not in_code_fence

        is_heading = (not in_code_fence) and (
            line.startswith("#") or line.startswith("\\section") or line.startswith("\\chapter")
        )
        if buf_len >= max_chars and not in_code_fence:
            chunk_str = "".join(buf).strip()
            if len(chunk_str) >= min_chars:
                chunks.append(chunk_str)
            buf = []
            buf_len = 0
        elif is_heading and buf_len >= min_chars * 2:
            chunk_str = "".join(buf).strip()
            chunks.append(chunk_str)
            buf = []
            buf_len = 0

        buf.append(line)
        buf_len += len(line)

    tail = "".join(buf).strip()
    if len(tail) >= min_chars:
        chunks.append(tail)
    return chunks


def ingest_directory(
    folder: Path,
    slug: str,
    domain: str,
    license_spdx: str,
    extensions: tuple[str, ...],
    max_chunks: int = 200,
) -> List[dict]:
    records: List[dict] = []
    if not folder.exists():
        return records

    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in extensions:
            continue
        if any(part.startswith(".") for part in path.parts):
            continue
        try:
            content = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue

        rel_name = path.relative_to(folder).as_posix()
        for idx, ch in enumerate(split_into_semantic_chunks(content, ext=path.suffix.lower())):
            records.append(
                {
                    "doc_id": f"{slug}_{path.stem}_{idx}",
                    "language": domain,
                    "license": license_spdx,
                    "source": f"{slug}/{rel_name}",
                    "text": f"# [{domain} | {slug}/{rel_name}]\n\n{ch}",
                }
            )
            if len(records) >= max_chunks:
                return records
    return records


def clone_source(src: OpenKnowledgeSource, repo_dir: Path) -> None:
    if src.sparse and src.subdir:
        subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", "--quiet", src.git_url, str(repo_dir)],
            check=True,
            timeout=180,
        )
        subprocess.run(
            ["git", "-C", str(repo_dir), "sparse-checkout", "set", src.subdir],
            check=True,
            timeout=120,
        )
    else:
        subprocess.run(
            ["git", "clone", "--depth", "1", "--quiet", src.git_url, str(repo_dir)],
            check=True,
            timeout=180,
        )


def clone_and_ingest_catalog(selected_slugs: Iterable[str], max_per_source: int) -> List[dict]:
    all_records: List[dict] = []
    wanted = set(selected_slugs)

    for src in OPEN_CATALOG:
        if wanted and src.slug not in wanted:
            continue
        print(f"[Ingest] Скачивание {src.slug} ({src.license_spdx})...")
        with tempfile.TemporaryDirectory() as tmp:
            repo_dir = Path(tmp) / src.slug
            try:
                clone_source(src, repo_dir)
            except Exception as exc:
                print(f"  [WARN] Пропущен {src.slug}: {exc}")
                continue
            target_dir = (repo_dir / src.subdir) if src.subdir else repo_dir
            recs = ingest_directory(
                target_dir,
                slug=src.slug,
                domain=src.language_or_domain,
                license_spdx=src.license_spdx,
                extensions=src.extensions,
                max_chunks=max_per_source,
            )
            print(f"         -> Загружено чистых глав/секций: {len(recs)}")
            all_records.extend(recs)
    return all_records


def main() -> None:
    ap = argparse.ArgumentParser(description="Ingest open OS/Network books & official multi-language docs into Replay Mix")
    ap.add_argument("--list", action="store_true", help="Показать весь встроенный каталог открытых книг и доков")
    ap.add_argument("--sources", nargs="*", default=[], help="Список slug источников (по умолчанию — все 10 из каталога)")
    ap.add_argument("--max-chunks-per-source", type=int, default=80)
    ap.add_argument("--local-folder", type=Path, help="Дополнительная локальная папка с вашими личными .md/.txt/.rst книгами")
    ap.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "dataset" / "replay_foundations_cpt.jsonl",
    )
    args = ap.parse_args()

    if args.list:
        print("Доступные легальные открытые тома и языковые документации:")
        for s in OPEN_CATALOG:
            print(f"  • {s.slug:<28} | {s.language_or_domain:<24} | {s.license_spdx:<16} | {s.git_url}")
        return

    existing: List[dict] = []
    if args.output.exists():
        for line in args.output.read_text(encoding="utf-8").splitlines():
            if line.strip():
                existing.append(json.loads(line))

    added: List[dict] = []
    if args.local_folder:
        local_recs = ingest_directory(
            args.local_folder,
            slug="user_local_library",
            domain="local_books_and_docs",
            license_spdx="User-Local-Copy",
            extensions=(".md", ".txt", ".rst"),
            max_chunks=args.max_chunks_per_source * 2,
        )
        print(f"[Local] Из папки '{args.local_folder}' нарезано глав: {len(local_recs)}")
        added.extend(local_recs)
    else:
        added.extend(clone_and_ingest_catalog(args.sources, args.max_chunks_per_source))

    seen_ids = {r["doc_id"] for r in existing}
    for r in added:
        if r["doc_id"] not in seen_ids:
            existing.append(r)
            seen_ids.add(r["doc_id"])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in existing) + "\n",
        encoding="utf-8",
    )
    total_mb = args.output.stat().st_size / (1024 * 1024)
    print(f"[OK] Итоговый корпус фундаментальных книг и документации: {len(existing)} глав/секций ({total_mb:.2f} МБ) -> {args.output}")


if __name__ == "__main__":
    main()
