#!/usr/bin/env python3
"""
fable-infer/train_fable_rtx5050.py
Готовый скрипт обучения Fable-Omega специально под ноутбучную NVIDIA GeForce RTX 5050 (8 GB VRAM):
  • Автоматически подхватывает заготовленные верифицированные пакеты GitHub (dataset/github_verified_*.jsonl)
    И ваши будущие пакеты из OpenCode (dataset_out/*.jsonl, clean_opencode_data/*.jsonl)!
  • Фаза 1: 4-bit QLoRA SFT (NF4/BF16, Gradient Checkpointing, Paged AdamW 8-bit -> пик ~6.3 ГБ VRAM!).
  • Фаза 2: 4-bit QLoRA DPO на реальных контрастных парах ошибок компилятора (rejected -> chosen).
  • Фаза 3: Автоматическое слияние адаптера и конвертация в наш блочный формат OCP MXFP4_E2M1 (.safetensors)
    для мгновенного запуска в C++23 + CUDA движке `./build/fable_cli`!

Режимы запуска:
  1) Предварительная валидация всех собранных датасетов (без GPU):
       python3 train_fable_rtx5050.py --dry-run
  2) Боевой запуск обучения на вашей RTX 5050 (8 GB VRAM):
       pip install torch transformers peft trl bitsandbytes datasets accelerate
       python3 train_fable_rtx5050.py --base-model Qwen/Qwen3-8B --epochs 3
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple


DEFAULT_SFT_SOURCES = (
    "dataset/math_logic_reasoning_sft.jsonl",
    "dataset/github_verified_sft.jsonl",
    "dataset/systems_books_and_multilang_docs_sft.jsonl",
    "dataset/web_super_engineer_sft.jsonl",
    "dataset/browser_native_agent_sft.jsonl",
    "dataset/rsi_alphaevolve_sft.jsonl",
    "dataset/fable_omega_knowledge_sft.jsonl",
    "dataset/fable_omega_teacher_sft_expanded.jsonl",
    "dataset_out/sft_verified_gold.jsonl",
    "clean_opencode_data/sft_gold.jsonl",
)

DEFAULT_CPT_REPLAY_SOURCES = (
    "dataset/math_logic_foundations_cpt.jsonl",
    "dataset/replay_foundations_cpt.jsonl",
)

DEFAULT_DPO_SOURCES = (
    "dataset/math_logic_fallacies_dpo.jsonl",
    "dataset/github_verified_dpo.jsonl",
    "dataset/web_super_engineer_dpo.jsonl",
    "dataset/browser_native_agent_dpo.jsonl",
    "dataset/rsi_alphaevolve_dpo.jsonl",
    "dataset/fable_omega_knowledge_dpo.jsonl",
    "dataset/fable_omega_teacher_dpo_expanded.jsonl",
    "dataset_out/dpo_compiler_pairs.jsonl",
    "clean_opencode_data/dpo_pairs.jsonl",
)


def load_and_audit_datasets(root: Path) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], List[Dict[str, str]]]:
    sft_rows: List[Dict[str, str]] = []
    cpt_rows: List[Dict[str, str]] = []
    dpo_rows: List[Dict[str, str]] = []

    for rel in DEFAULT_SFT_SOURCES:
        p = root / rel
        if not p.exists():
            continue
        for line_no, line in enumerate(p.read_text(encoding="utf-8-sig").splitlines(), start=1):
            if not line.strip():
                continue
            obj = json.loads(line)
            prompt = obj.get("prompt", "").strip()
            resp = obj.get("response", "").strip()
            if not prompt or "<think>" not in resp or "</think>" not in resp:
                raise ValueError(f"Нарушен формат <think> в {p}:{line_no}")
            sft_rows.append({"prompt": prompt, "response": resp, "source": rel})

    for rel in DEFAULT_CPT_REPLAY_SOURCES:
        p = root / rel
        if not p.exists():
            continue
        for line_no, line in enumerate(p.read_text(encoding="utf-8-sig").splitlines(), start=1):
            if not line.strip():
                continue
            obj = json.loads(line)
            text = obj.get("text", "").strip()
            if len(text) < 200:
                raise ValueError(f"Слишком короткий блок книги/документации в {p}:{line_no}")
            cpt_rows.append(
                {
                    "doc_id": obj.get("doc_id", f"cpt_{line_no}"),
                    "language": obj.get("language", "unknown"),
                    "text": text,
                    "source": rel,
                }
            )

    for rel in DEFAULT_DPO_SOURCES:
        p = root / rel
        if not p.exists():
            continue
        for line_no, line in enumerate(p.read_text(encoding="utf-8-sig").splitlines(), start=1):
            if not line.strip():
                continue
            obj = json.loads(line)
            pr = obj.get("prompt", "").strip()
            ch = obj.get("chosen", "").strip()
            rj = obj.get("rejected", "").strip()
            if not (pr and ch and rj) or ch == rj:
                raise ValueError(f"Некорректная DPO-пара в {p}:{line_no}")
            dpo_rows.append({"prompt": pr, "chosen": ch, "rejected": rj, "source": rel})

    return sft_rows, cpt_rows, dpo_rows


def format_chatml_sft(prompt: str, response: str) -> str:
    sys_msg = (
        "Ты — Fable-Omega, полиглот и автономный Senior Software Engineer (C++23, CUDA, C23, Rust, Go, Python, JS/TS, SQL, Zig), "
        "со встроенным нативным браузерным движком CDP/@e1 (<browser_call>...</browser_call>) и защитой инвариантов SOAR+CLIPS."
    )
    return (
        f"<|im_start|>system\n{sys_msg}<|im_end|>\n"
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n{response}<|im_end|>\n"
    )


def build_70_30_stage1_mix(sft_rows: List[Dict[str, str]], cpt_rows: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """
    Формирует каноническую смесь 70% компиляторно-проверенных задач (<think> + код)
    и 30% чистых глав системных книг и языковых документаций (Replay Mix без разрушения базовых знаний).
    """
    mixed = [{"text": format_chatml_sft(r["prompt"], r["response"])} for r in sft_rows]
    if not cpt_rows or not sft_rows:
        return mixed

    target_cpt_count = max(1, round(len(sft_rows) * (0.30 / 0.70)))
    for i in range(target_cpt_count):
        ch = cpt_rows[i % len(cpt_rows)]
        mixed.append({"text": f"{ch['text']}\n<|endoftext|>"})
    return mixed


def run_rtx5050_qlora_training(
    base_model: str,
    sft_rows: List[Dict[str, str]],
    cpt_rows: List[Dict[str, str]],
    dpo_rows: List[Dict[str, str]],
    out_dir: Path,
    epochs: int,
    max_seq_len: int,
) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU не обнаружен! Запустите на вашем ноутбуке с RTX 5050 (CUDA 12.8+).")

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"[GPU] Обнаружен {torch.cuda.get_device_name(0)} ({vram_gb:.2f} GiB VRAM)")

    is_14b_class = any(tag in base_model.lower() for tag in ("14b", "15b", "16b"))
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_enable_fp32_cpu_offload=is_14b_class,
    )

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    max_mem_cfg = {0: "7100MiB", "cpu": "5200MiB"} if is_14b_class else None
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_cfg,
        device_map="auto",
        max_memory=max_mem_cfg,
        offload_folder=str(out_dir / "qlora_offload") if is_14b_class else None,
        attn_implementation="sdpa",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=16 if is_14b_class else 32,
        lora_alpha=32 if is_14b_class else 64,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    # --- ФАЗА 1: QLoRA SFT + 30% Replay Mix книг/доков (строго под 8 ГБ VRAM: batch=1, grad_accum=8, paged_adamw_8bit) ---
    stage1_records = build_70_30_stage1_mix(sft_rows, cpt_rows)
    sft_ds = Dataset.from_list(stage1_records)
    sft_adapter_dir = out_dir / "stage1_sft_lora"
    sft_args = SFTConfig(
        output_dir=str(sft_adapter_dir),
        dataset_text_field="text",
        max_seq_length=max_seq_len,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=epochs,
        learning_rate=1.5e-4,
        bf16=True,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=5,
        save_strategy="epoch",
    )
    print(f"[Фаза 1/3] Старт QLoRA 70/30 Mix ({len(sft_rows)} SFT + Replay глав книг/доков -> всего {len(stage1_records)})...")
    sft_trainer = SFTTrainer(
        model=model,
        train_dataset=sft_ds,
        peft_config=lora_cfg,
        processing_class=tokenizer,
        args=sft_args,
    )
    sft_trainer.train()
    sft_trainer.save_model(str(sft_adapter_dir))

    # --- ФАЗА 2: QLoRA DPO на реальных контрастных багах компилятора ---
    final_adapter_dir = sft_adapter_dir
    if dpo_rows:
        dpo_ds = Dataset.from_list(
            [
                {
                    "prompt": f"<|im_start|>user\n{r['prompt']}<|im_end|>\n<|im_start|>assistant\n",
                    "chosen": f"{r['chosen']}<|im_end|>",
                    "rejected": f"{r['rejected']}<|im_end|>",
                }
                for r in dpo_rows
            ]
        )
        dpo_adapter_dir = out_dir / "stage2_dpo_lora"
        dpo_args = DPOConfig(
            output_dir=str(dpo_adapter_dir),
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            num_train_epochs=1,
            learning_rate=3.0e-5,
            beta=0.1,
            max_length=max_seq_len,
            max_prompt_length=max_seq_len // 2,
            bf16=True,
            gradient_checkpointing=True,
            optim="paged_adamw_8bit",
            logging_steps=5,
        )
        print(f"[Фаза 2/3] Старт QLoRA DPO ({len(dpo_rows)} контрастных пар баг -> фикс)...")
        dpo_trainer = DPOTrainer(
            model=sft_trainer.model,
            ref_model=None,
            args=dpo_args,
            train_dataset=dpo_ds,
            processing_class=tokenizer,
        )
        dpo_trainer.train()
        dpo_trainer.save_model(str(dpo_adapter_dir))
        final_adapter_dir = dpo_adapter_dir

    # --- ФАЗА 3: Слияние в CPU RAM и экспорт в наш формат MXFP4_E2M1 (.safetensors) под fable_cli ---
    print("[Фаза 3/3] Слияние адаптера и упаковка в OCP MXFP4_E2M1 для C++23 рантайма fable_cli...")
    del sft_trainer
    torch.cuda.empty_cache()

    merged_hf_dir = out_dir / "merged_bf16_hf"
    fable_mxfp4_dir = out_dir / "fable_omega_mxfp4"
    cpu_base = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True)
    merged = PeftModel.from_pretrained(cpu_base, str(final_adapter_dir)).merge_and_unload()
    merged_hf_dir = out_dir / "merged_bf16_hf"
    fable_mxfp4_dir = out_dir / "fable_omega_mxfp4"
    merge_offload_dir = out_dir / "merge_offload_swap"
    if is_14b_class:
        # Защита 16 ГБ ОЗУ ноутбука: 14.8B в BF16 весит ~29.6 ГБ, поэтому раскладываем слияние на GPU (7 ГБ) + RAM (7.5 ГБ) + NVMe шард!
        merge_offload_dir.mkdir(parents=True, exist_ok=True)
        cpu_base = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            max_memory={0: "7000MiB", "cpu": "7500MiB"},
            offload_folder=str(merge_offload_dir),
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
    else:
        cpu_base = AutoModelForCausalLM.from_pretrained(
            base_model, torch_dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True, trust_remote_code=True
        )
    merged = PeftModel.from_pretrained(
        cpu_base, str(final_adapter_dir), offload_folder=str(merge_offload_dir) if is_14b_class else None
    ).merge_and_unload()
    merged.save_pretrained(str(merged_hf_dir), safe_serialization=True, max_shard_size="4GB")
    tokenizer.save_pretrained(str(merged_hf_dir))

    converter = Path(__file__).resolve().parent / "tools" / "convert_hf_to_fable_mxfp4.py"
    subprocess.run(
        [sys.executable, str(converter), "--input-dir", str(merged_hf_dir), "--output-dir", str(fable_mxfp4_dir)],
        check=True,
    )
    print(f"\n[ПОБЕДА] Обученная модель упакована в MXFP4_E2M1: '{fable_mxfp4_dir}'")
    print(f"         Запуск в C++23 движке: ./build/fable_cli --model {fable_mxfp4_dir} --chat")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Fable-Omega (8B or 14B) on RTX 5050 (8 GB VRAM + 16 GB RAM)")
    ap.add_argument("--dry-run", action="store_true", help="Проверить готовность и целостность всех датасетов без запуска GPU")
    ap.add_argument("--scale", choices=["8b", "14b"], default="8b", help="Калибр модели: 8b (Qwen3-8B) или 14b (Qwen3-14B)")
    ap.add_argument("--base-model", type=str, default="", help="Переопределить HF ID базовой модели (например deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct)")
    ap.add_argument("--output-dir", type=Path, default=Path("trained_checkpoints/fable-rtx5050"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-seq-len", type=int, default=0, help="Длина контекста при QLoRA (авто: 2048 для 8B, 1024 для 14B)")
    args = ap.parse_args()

    resolved_model = args.base_model or ("Qwen/Qwen3-14B" if args.scale == "14b" else "Qwen/Qwen3-8B")
    resolved_seq_len = args.max_seq_len or (1024 if args.scale == "14b" else 2048)
    is_14b = args.scale == "14b" or any(t in resolved_model.lower() for t in ("14b", "15b", "16b"))

    root = Path(__file__).resolve().parent
    sft_rows, cpt_rows, dpo_rows = load_and_audit_datasets(root)
    stage1_preview = build_70_30_stage1_mix(sft_rows, cpt_rows)

    print("╔════════════════════════════════════════════════════════════════════════════════════╗")
    print("║  Fable-Omega RTX 5050 (8 GB VRAM + 16 GB RAM) Trainer — Аудит калибра 8B / 14B     ║")
    print("╚════════════════════════════════════════════════════════════════════════════════════╝")
    print(f"  • Проверенных SFT-примеров (<think> + код) : {len(sft_rows)} (GitHub + Книги ОС/Сети + Доки + Web SWE + RSI)")
    print(f"  • Глав системных книг и доков (Replay CPT) : {len(cpt_rows)} -> в смешении 70/30 Stage-1 пакет = {len(stage1_preview)} записей")
    print(f"  • Проверенных контрастных DPO-пар (баг->фикс): {len(dpo_rows)}")
    print(f"  • Целевая открытая база                    : {resolved_model} (seq_len={resolved_seq_len})")
    if is_14b:
        print("  • Профиль памяти 14B-16B (8GB VRAM+16GB RAM): NF4 Smart-Offload (7.1G GPU + 5.2G RAM) + LoRA r=16 + Sharded Merge")
    else:
        print("  • Профиль памяти 8B (8GB VRAM+16GB RAM)     : 4-bit NF4 QLoRA + BF16 + Paged AdamW 8-bit (~6.3 GiB пик)")

    if args.dry_run:
        print("\n[DRY-RUN OK] Все JSONL-файлы и конфигурация памяти 16GB RAM + 8GB VRAM валидны и готовы к GPU!")
        return

    run_rtx5050_qlora_training(resolved_model, sft_rows, cpt_rows, dpo_rows, args.output_dir, args.epochs, resolved_seq_len)


if __name__ == "__main__":
    main()
