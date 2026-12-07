# Fable-Omega

Fable-Omega — исследовательский C++23/Python проект для экспериментов с нейросимвольным runtime, browser gateway, from-scratch обучением и MoE-архитектурой.

Проект состоит из нескольких уровней:

- C++23 runtime `fable_cli` с загрузчиком checkpoint, tokenizer, CPU kernels и экспериментальным browser gateway;
- optional CUDA kernels и Debian build path;
- Python trainer с нативным from-scratch прототипом;
- отдельный RTX 5050 QLoRA/SFT/DPO pipeline для экспериментов с внешней base model;
- JSONL datasets для CPT, SFT, DPO, browser/tool use, systems и verified engineering data;
- проектная архитектура Fable-Omega и backlog масштабирования к MoE.

Текущий код — исследовательский прототип. Заявленная цель `60–120B total / до 12B active` ещё не реализована: нет production distributed MoE trainer, expert parallelism, sharded large checkpoint workflow или полного MXFP6 runtime.

## Быстрые ссылки

- [Статус проекта и границы claims](docs/PROJECT_STATUS.md)
- [Сборка на Debian](DEBIAN_BUILD.md)
- [Контракт модели, checkpoint и dtype](docs/MODEL_AND_RUNTIME_CONTRACT.md)
- [Обучение и датасеты](docs/TRAINING_AND_DATA.md)
- [Teacher и distillation](docs/TEACHER_DISTILLATION.md)
- [NativeBrowserEngine](docs/NATIVE_BROWSER_ENGINE.md)
- [План проверяемого развития](docs/FABLE_OMEGA_NEXT_PROPOSALS.md)
- [Архитектурная гипотеза](FABLE_OMEGA_ARCHITECTURE.md)
- [Runbook RTX 5050](RUNBOOK_RTX5050.md)

## Что проверять перед заявлением о результате

Любое утверждение о скорости, качестве, active parameters, VRAM или совместимости должно сопровождаться:

- точным checkpoint и tokenizer revision;
- командой запуска и seed;
- CPU reference или baseline;
- измерением, а не только расчётной оценкой;
- checksum артефактов;
- описанием hardware и backend.

Теоретические механизмы в `FABLE_OMEGA_ARCHITECTURE.md` обозначают направление исследования. Они не считаются реализованными только потому, что для них приведена формула или название.

## Минимальный Debian smoke test

```bash
./build_debian.sh --cpu
./build/fable_cli --help
./build/fable_cli --verify-25
```

CUDA включается явно:

```bash
./build_debian.sh --cuda --arch 120
```

Подробности и ограничения находятся в [DEBIAN_BUILD.md](DEBIAN_BUILD.md).
