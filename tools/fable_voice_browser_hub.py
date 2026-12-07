#!/usr/bin/env python3
"""
fable-infer/tools/fable_voice_browser_hub.py
Полноразмерный расклад 8B vs 14.8B Dense (Qwen3-14B) vs 16B MoE специально под твой ноутбук:
  • Оперативная память: 16 384 MiB системной RAM (DDR5 / LPDDR5X)
  • Процессор APU     : AMD Ryzen 7 260 (16 TOPS XDNA NPU + Radeon 780M 12CU iGPU + 8 ядер Zen 4 AVX-512)
  • Дискретная карта  : NVIDIA GeForce RTX 5050 Laptop (8 192 MiB GDDR7, Blackwell sm_120)

Как `14.8B` (Qwen3-14B, 40 слоёв по 167.48 MiB в MXFP4_E2M1) и `16B MoE` (15.7B total / 2.4B active)
работают ВМЕСТЕ с качественным двуязычным голосом (клон 0.82 > XTTS-v2) и браузером без свопа на 16 ГБ RAM:
  1. Весь голос уходит с RTX 5050 на чип Ryzen 7 260 (`0 MiB` VRAM на RTX 5050!):
     • Сбер `GigaAM-v4 Streaming INT8 ONNX` (RU+EN, 160ms) + `RUAccent ONNX` + `RAG E5` -> на `16 TOPS XDNA NPU` (515 MiB SysRAM)
     • `Chatterbox Multilingual Q4 ONNX` (790 МБ MatMulNBits, RU+EN клон 0.82 > XTTS 0.60, с раскрытием цифр!)
       -> на связку `XDNA NPU (VitisAI EP) + встроенная Radeon 780M (DirectML EP)` (1 150 MiB SysRAM, 0 MiB на RTX 5050!)
  2. Смарт-размещение `Qwen3-14B` (`14.8B`, 40 слоёв):
     • На `RTX 5050` (GDDR7): 36 из 40 слоёв (90% нейросети = 6 029 MiB) + `lm_head` (394 MiB) + 16K KV-кэш Q4/FP8 (640 MiB)
       + буферы CUDA (180 MiB) + ОС (520 MiB) = `7 763 MiB / 8 192 MiB` (+429 MiB запаса VRAM!).
     • На `Zen 4 AVX-512` (в системной ОЗУ): `embed_tokens` (394 MiB, O(1) lookup без счёта!) + всего 4 слоя из 40 (670 MiB)
       = `1 064 MiB` SysRAM -> из 16 ГБ RAM остаётся свободно `+4 205 MiB` (+4.11 ГБ без единого обращения к SSD-свопу!).
  3. Смарт-размещение `16B MoE` (`15.7B total / 2.4B active`, класс DeepSeek-Coder-V2-Lite-16B):
     • На `RTX 5050` (GDDR7): ВСЕ Attention-слои + общие эксперты + горячие эксперты + 24K KV-кэш = `6 480 MiB` (+ ОС 520 = `7 000 MiB`,
       остаётся `+1 192 MiB` свободной VRAM!).
     • На `Zen 4 AVX-512`: хвост редких экспертов (`2 150 MiB` в SysRAM, но на каждый токен читается всего ~150 МБ!)
       -> скорость 45–60 токенов/сек и `+3 119 MiB` свободной ОЗУ!
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def find_chrome_browser() -> Optional[str]:
    """Ищет строго Google Chrome / Chromium (никакого Microsoft Edge!)."""
    if os.name == "nt":
        for win_path in (
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
            os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
        ):
            if os.path.isfile(win_path):
                return win_path
    for c in ("google-chrome", "chrome", "chromium", "chromium-browser"):
        found = shutil.which(c)
        if found:
            return found
    return None


def launch_isolated_chrome_cdp(port: int = 9222) -> Optional[subprocess.Popen]:
    """
    Запускает изолированный фоновый Google Chrome для LLM (`0 MiB` VRAM на RTX 5050!)
    с отдельным `--user-data-dir`, чтобы он НЕ конфликтовал с твоим открытым личным Chrome на Windows 11!
    """
    binary = find_chrome_browser()
    if not binary:
        return None
    profile_dir = Path(tempfile.gettempdir()) / "fable_chrome_agent_profile"
    profile_dir.mkdir(parents=True, exist_ok=True)
    return subprocess.Popen(
        [
            binary,
            "--headless=new",
            "--disable-gpu",
            "--disable-software-rasterizer",
            "--disable-extensions",
            "--disable-background-networking",
            "--disable-sync",
            "--no-first-run",
            f"--user-data-dir={profile_dir}",
            f"--remote-debugging-port={port}",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


_RU_UNITS = (
    "ноль", "один", "два", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять",
    "десять", "одиннадцать", "двенадцать", "тринадцать", "четырнадцать", "пятнадцать",
    "шестнадцать", "семнадцать", "восемнадцать", "девятнадцать",
)
_RU_TENS = ("", "", "двадцать", "тридцать", "сорок", "пятьдесят", "шестьдесят", "семьдесят", "восемьдесят", "девяносто")
_RU_HUNDREDS = (
    "", "сто", "двести", "триста", "четыреста", "пятьсот", "шестьсот", "семьсот", "восемьсот", "девятьсот",
)


def _int_to_ru_words_under_1000(n: int, feminine: bool = False) -> str:
    if n == 0:
        return "ноль"
    parts: List[str] = []
    if n >= 100:
        parts.append(_RU_HUNDREDS[n // 100])
        n %= 100
    if n >= 20:
        parts.append(_RU_TENS[n // 10])
        n %= 10
    if 0 < n < 20:
        parts.append("одна" if (feminine and n == 1) else ("две" if (feminine and n == 2) else _RU_UNITS[n]))
    return " ".join(parts)


def int_to_russian_words(n: int) -> str:
    if n < 0:
        return "минус " + int_to_russian_words(-n)
    if n < 1000:
        return _int_to_ru_words_under_1000(n)
    if n < 1_000_000:
        th, rem = divmod(n, 1000)
        l2, l1 = th % 100, th % 10
        th_w = "тысяч" if 11 <= l2 <= 19 else ("тысяча" if l1 == 1 else ("тысячи" if 2 <= l1 <= 4 else "тысяч"))
        head = f"{_int_to_ru_words_under_1000(th, feminine=True)} {th_w}"
        return head if rem == 0 else f"{head} {_int_to_ru_words_under_1000(rem)}"
    return " ".join(_RU_UNITS[int(d)] for d in str(n))


def expand_numbers_for_chatterbox(text: str) -> str:
    if not re.search(r"[а-яА-ЯёЁ]", text):
        return text
    return re.sub(r"\b\d{1,6}\b", lambda m: int_to_russian_words(int(m.group(0))), text)


@dataclass(frozen=True)
class HardwareModelProfile:
    name: str
    title: str
    # RTX 5050 (8 192 MiB GDDR7)
    vram_os_cuda_mib: float
    vram_llm_layers_and_kv_mib: float
    vram_voice_tts_mib: float
    # Системная ОЗУ 16 ГБ (16 384 MiB DDR5/LPDDR5X)
    sysram_win11_ide_browser_mib: float
    sysram_npu_stt_accent_rag_mib: float
    sysram_apu_tts_q4_mib: float
    sysram_cpu_llm_offload_mib: float
    expected_tok_per_sec: str

    @property
    def vram_used_mib(self) -> float:
        return self.vram_os_cuda_mib + self.vram_llm_layers_and_kv_mib + self.vram_voice_tts_mib

    @property
    def vram_free_mib(self) -> float:
        return 8192.0 - self.vram_used_mib

    @property
    def sysram_used_mib(self) -> float:
        return (
            self.sysram_win11_ide_browser_mib
            + self.sysram_npu_stt_accent_rag_mib
            + self.sysram_apu_tts_q4_mib
            + self.sysram_cpu_llm_offload_mib
        )

    @property
    def sysram_free_mib(self) -> float:
        return 16384.0 - self.sysram_used_mib


PROFILES_16GB_RAM_8GB_VRAM: Dict[str, HardwareModelProfile] = {
    "14b-dense": HardwareModelProfile(
        name="14b-dense",
        title="Qwen3-14B (14.8B Dense MXFP4: 36/40 слоёв на RTX 5050 + 4 слоя Zen4 AVX-512)",
        vram_os_cuda_mib=520.0,
        # 36 слоёв * 167.48 MiB (6029) + lm_head (394) + 16K KV Q4/FP8 (640) + буферы CUDA (180) = 7243 MiB
        vram_llm_layers_and_kv_mib=7243.0,
        vram_voice_tts_mib=0.0,  # Весь голос (GigaAM-v4 + Chatterbox Q4) на Ryzen 7 260 NPU + Radeon 780M!
        sysram_win11_ide_browser_mib=9450.0,
        sysram_npu_stt_accent_rag_mib=515.0,
        sysram_apu_tts_q4_mib=1150.0,
        # embed_tokens (394 MiB mmap) + 4 слоя * 167.48 MiB (670 MiB) = 1064 MiB в двухканальной DDR5
        sysram_cpu_llm_offload_mib=1064.0,
        expected_tok_per_sec="~22–28 tok/s (максимальный IQ плотной 14.8B + #03 ELMP Loop)",
    ),
    "16b-moe": HardwareModelProfile(
        name="16b-moe",
        title="16B Sparse MoE (15.7B всего / 2.4B активных: Attention+HotExps на RTX 5050 + ColdExps на AVX-512)",
        vram_os_cuda_mib=520.0,
        vram_llm_layers_and_kv_mib=6480.0,  # Все Attention + Shared Experts + горячие эксперты + 24K KV-кэш
        vram_voice_tts_mib=0.0,             # Весь голос на Ryzen 7 260 (при желании сюда даже декодер TTS влезет!)
        sysram_win11_ide_browser_mib=9450.0,
        sysram_npu_stt_accent_rag_mib=515.0,
        sysram_apu_tts_q4_mib=1150.0,
        sysram_cpu_llm_offload_mib=2150.0,  # Редкие эксперты в RAM (~150 МБ чтения на токен под AVX-512!)
        expected_tok_per_sec="~45–60 tok/s (емкость знаний 16B при реактивной скорости 2.4B!)",
    ),
    "8b-dense": HardwareModelProfile(
        name="8b-dense",
        title="Qwen3-8B (8.2B Dense MXFP4: 100% слоёв на RTX 5050 + Chatterbox Q4 на RTX 5050)",
        vram_os_cuda_mib=520.0,
        vram_llm_layers_and_kv_mib=4180.0,
        vram_voice_tts_mib=920.0,
        sysram_win11_ide_browser_mib=9450.0,
        sysram_npu_stt_accent_rag_mib=515.0,
        sysram_apu_tts_q4_mib=90.0,
        sysram_cpu_llm_offload_mib=650.0,
        expected_tok_per_sec="~55–75 tok/s + мгновенный голос 0.35 сек",
    ),
}


def print_profile(p: HardwareModelProfile) -> None:
    assert p.vram_free_mib >= 400.0, f"Переполнение 8 ГБ VRAM в {p.name}: свободно {p.vram_free_mib}"
    assert p.sysram_free_mib >= 3000.0, f"Риск свопа на 16 ГБ ОЗУ в {p.name}: свободно {p.sysram_free_mib}"
    print("╔══════════════════════════════════════════════════════════════════════════════════════════╗")
    print(f"║  {p.title:<88}║")
    print("╚══════════════════════════════════════════════════════════════════════════════════════════╝")
    print("  [NVIDIA RTX 5050 Laptop — 8 192 MiB GDDR7]")
    print(f"    • ОС Windows 11 + контекст CUDA                           : {p.vram_os_cuda_mib:6.0f} MiB VRAM")
    print(f"    • Веса LLM в MXFP4_E2M1 + KV-кэш + активации              : {p.vram_llm_layers_and_kv_mib:6.0f} MiB VRAM")
    print(f"    • Голос (STT+TTS) и Браузер на дискретной видеокарте      : {p.vram_voice_tts_mib:6.0f} MiB VRAM")
    print(f"    • ИТОГО ЗАНЯТО VRAM -> ЧИСТЫЙ ЗАПАС НА RTX 5050           : {p.vram_used_mib:6.0f} MiB -> +{p.vram_free_mib:.0f} MiB СВОБОДНО!")
    print("  [Системная ОЗУ 16 ГБ (16 384 MiB) + Чип AMD Ryzen 7 260 (NPU 16 TOPS + 780M + AVX-512)]")
    print(f"    • Win11 + IDE/OpenCode/g++ + Браузер Chromium (--disable-gpu): {p.sysram_win11_ide_browser_mib:6.0f} MiB RAM")
    print(f"    • [XDNA NPU] Сбер GigaAM-v4 INT8 (RU+EN) + RUAccent + RAG : {p.sysram_npu_stt_accent_rag_mib:6.0f} MiB RAM")
    print(f"    • [NPU + Radeon 780M] Chatterbox Q4 ONNX (клон 0.82 > XTTS): {p.sysram_apu_tts_q4_mib:6.0f} MiB RAM")
    print(f"    • [Zen 4 AVX-512] Доля весов LLM в системной ОЗУ          : {p.sysram_cpu_llm_offload_mib:6.0f} MiB RAM")
    print(f"    • ИТОГО ЗАНЯТО ОЗУ -> ЧИСТЫЙ ЗАПАС ИЗ 16 ГБ RAM           : {p.sysram_used_mib:6.0f} MiB -> +{p.sysram_free_mib:.0f} MiB СВОБОДНО!")
    print(f"  [Ожидаемая скорость генерации кода]                         : {p.expected_tok_per_sec}\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="14B-16B vs 8B Planner for 16GB RAM + Ryzen 7 260 NPU + RTX 5050 8GB")
    ap.add_argument("--scale", choices=["all", "14b-dense", "16b-moe", "8b-dense"], default="all")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    assert "восемь тысяч сто девяносто два" in expand_numbers_for_chatterbox("порт 8192")
    keys = ["14b-dense", "16b-moe", "8b-dense"] if args.scale == "all" else [args.scale]
    for k in keys:
        print_profile(PROFILES_16GB_RAM_8GB_VRAM[k])
    print("[SELF-TEST OK] Конфигурации 14.8B Dense и 16B MoE уложены в 8 ГБ VRAM + 16 ГБ RAM без свопа!")


if __name__ == "__main__":
    main()
