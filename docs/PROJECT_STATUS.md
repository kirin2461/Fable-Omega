# Статус Fable-Omega

Документ является кратким источником правды для текущего состояния проекта. Если этот файл расходится с архитектурной презентацией или оценкой в runbook, для описания реализованного поведения следует использовать этот файл и код.

Дата ревизии: 2026-12-08.

## Назначение

Fable-Omega объединяет экспериментальный C++23 inference runtime, Python training scripts, datasets для engineering/tool-use обучения и проект MoE-модели с малым активным числом параметров. Публичное имя системы — **Fable-Omega**. `fable::genesis` и `include/fable/genesis/` являются внутренними именами и не должны использоваться как название продукта.

## Матрица готовности

| Область | Сейчас | Статус | Следующее доказательство |
|---|---|---|---|
| CPU C++ runtime | `fable_cli`, micro-checkpoint, tokenizer, loader и CPU path | Реализовано для прототипа | повторяемый baseline и tests |
| CUDA build | опциональная CMake-сборка и CUDA source files | Частично реализовано | фактический forward через CUDA backend + parity |
| CUDA inference | текущий основной linear path CPU-first | Не доказано | device buffers, launch, sync и benchmark |
| safetensors | mmap loader и экспериментальные dtype | Частично реализовано | полная schema validation до forward |
| MXFP4 | описан и используется в части текущего workflow | Экспериментально реализовано | round-trip и reconstruction tests |
| MXFP6 | направление для будущего формата | Не реализовано | wire-format RFC и CPU/CUDA decoder |
| NativeBrowserEngine offline | HTML distillation и policy-oriented prototype | Реализовано для тестового режима | unit tests и limits |
| NativeBrowserEngine CDP | внешний Chromium через CDP | Частично реализовано | AX tree, DOM mapping, robust WebSocket |
| from-scratch trainer | малый loop-transformer prototype | Реализовано как prototype | deterministic tests, checkpoint resume |
| RTX 5050 QLoRA | external base model + SFT/DPO | Экспериментальный отдельный путь | reproducible run и license audit |
| MoE 60–120B | design target | Не реализовано | distributed prototype and scaling evidence |
| 12B active/token | design target | Не доказано | per-layer accounting + telemetry |
| browser Internet safety | URL scheme checks and offline filtering | Недостаточно для Internet | DNS/IP/redirect policy and sandbox |

## Два несовместимых режима обучения

### Native from scratch

`train_fable_native_from_scratch.py` инициализирует собственную маленькую модель и обучает её без чужих базовых весов и без tensor merge. Это путь для проверки собственной архитектуры, tokenizer/data loop, checkpoint и будущего MoE.

Он не является trainer-ом модели 60–120B. Текущие presets — физические loop-модели примерно класса 1.6B и 2.5B; «эквивалентная глубина» от повторного применения слоёв не равна числу уникальных обучаемых параметров.

### RTX 5050 QLoRA/SFT/DPO

`train_fable_rtx5050.py` загружает указанную external base model, использует 4-bit loading и PEFT/QLoRA, затем SFT/DPO и конвертацию. Это не from-scratch обучение и не создаёт новую архитектуру Fable-Omega из случайной инициализации.

Эти два режима нельзя описывать одним словом «обучение Fable-Omega»: первый проверяет собственную модель, второй адаптирует внешнюю модель.

## Teacher policy

Nemotron 3.5 VL подходит для visual/browser задач. Инженерные teacher outputs могут использоваться для curated SFT/DPO. Внешний teacher передаёт данные, trajectories или при локальном запуске logits/hidden states; его веса не становятся весами Fable-Omega.

Текст, созданный teacher-ом, не является автоматически verified gold. Для code нужны compiler/tests/sanitizers, для browser — policy/CDP harness, для math — checker, для data — license/provenance audit.

## Целевые масштабы

Целевой MoE-профиль:

```text
60–120B total parameters
up to 12B active parameters per token
MXFP6 eventually for selected weight classes
BF16/FP8 or higher precision for sensitive paths until measured safe
```

Это roadmap target. Он требует distributed training, expert parallelism, sharded optimizer/checkpoint state, load balancing, capacity policy и измерения active parameters. MXFP6 снижает storage/датапоток, но сам по себе не снижает количество вычислений.

## Что нельзя считать доказанным

- наличие `kernels_cuda.cu` не означает GPU inference;
- наличие формулы не означает реализацию механизма;
- оценка VRAM не заменяет peak measurement;
- «эквивалентная глубина» loop-модели не равна уникальному parameter count;
- safetensors container не означает архитектурную совместимость;
- MXFP6 без wire format не является interoperable dtype;
- teacher answer не равен logits distillation;
- блокировка `file://` не закрывает SSRF;
- сертификат `DEDUCTIVELY_PROVEN` относится только к проверенному правилу и фактам, а не ко всему ответу.

## Приоритеты

1. baseline, schema validation и CPU reference tests;
2. настоящий CUDA GEMV path с CPU/CUDA parity;
3. browser network policy до разрешения Internet;
4. маленький настоящий MoE prototype с router/load metrics;
5. sharded checkpoint/resume и ingestion manifest;
6. точная MXFP6 specification;
7. только затем масштабирование, pruning, expert merging и advanced speculative mechanisms.
