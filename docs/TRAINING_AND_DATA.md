# Обучение и данные Fable-Omega

## Два разных training path

### Native from scratch

`train_fable_native_from_scratch.py` создаёт собственную модель из случайной инициализации. Он предназначен для проверки:

- tokenizer/data loop;
- native CPT/SFT/DPO phases;
- loop-transformer prototype;
- checkpoint и resume;
- будущего router/expert prototype.

Он не является распределённым trainer-ом для 60–120B MoE.

### RTX 5050 QLoRA

`train_fable_rtx5050.py` загружает external base model, использует 4-bit loading, PEFT/QLoRA, SFT/DPO и последующую конвертацию. Этот путь не является from-scratch training и не выполняет прямого merge несовместимых tensor weights.

## Роли наборов

- `*_foundations_cpt.jsonl` — продолжение pretraining на длинном тексте;
- `*_sft.jsonl` — prompt/response supervision;
- `*_dpo.jsonl` — chosen/rejected preference pairs;
- teacher datasets — curated synthetic outputs с provenance и domain tags;
- browser datasets — tool calls, observations и policy cases.

Текущие trainers подключают curated SFT/DPO sources и удаляют дубли по prompt. Это полезная базовая защита, но не заменяет document-level и near-duplicate deduplication.

## Канонические поля

SFT:

```json
{
  "id": "unique-row-id",
  "source": "dataset-or-teacher",
  "license": "MIT|Apache-2.0|project_policy|...",
  "domain": "cuda|cpp23|browser|math|...",
  "prompt": "...",
  "response": "<think>...</think>...",
  "verification": {
    "status": "verified|reviewed|synthetic|unverified",
    "checks": ["compiler", "tests"]
  }
}
```

DPO:

```json
{
  "id": "unique-row-id",
  "source": "...",
  "prompt": "...",
  "chosen": "...",
  "rejected": "...",
  "reason": "specific quality distinction"
}
```

CPT:

```json
{
  "doc_id": "stable-document-id",
  "language": "en|ru|...",
  "text": "...",
  "source": "...",
  "license": "...",
  "revision": "...",
  "sha256": "..."
}
```

## Verification policy

- C++/CUDA: compile, tests, ASan/UBSan where applicable;
- math/logic: checker or explicit reviewer status;
- browser: policy harness, mock CDP and stale-ref tests;
- claims about speed/memory: measured benchmark with command and hardware;
- web/books/code data: license, URL/revision and checksum;
- synthetic teacher text: retain teacher label and do not mark it gold automatically.

Секреты, API keys, cookies, private tokens, personal data и локальные filesystem paths должны фильтроваться до публикации dataset.

## Teacher data

Nemotron 3.5 VL используется как кандидат для visual/browser tasks. Engineering teacher outputs покрывают C++23, CUDA, Linux, checkpoint, MoE, security и debugging. При локальном запуске teacher может дополнительно давать logits/hidden states; обычный synthetic response не следует называть logit distillation.

Teacher weights не сливаются напрямую с Fable-Omega. При разных архитектурах используется distillation через outputs, trajectories, preferences или hidden states.

## Curriculum

1. tokenizer round-trip и маленький dense baseline;
2. CPT на очищенном общем корпусе;
3. SFT на verified engineering/tool-use data;
4. DPO на конкретных ошибках и опасных действиях;
5. небольшой настоящий MoE с router metrics;
6. distributed/sharded training;
7. pruning, expert merging и quantization после quality baseline.

## Масштабирование MoE

Для цели `60–120B total / до 12B active` нужны:

- real trainable router и experts;
- capacity factor и dropped-token policy;
- tokens-per-expert, entropy и overflow telemetry;
- expert parallelism и checkpoint sharding;
- resumable optimizer/RNG/dataloader state;
- validation slices по языкам, коду, math, browser и security;
- явный per-layer active parameter report.

Количество данных, доступное сейчас в проекте, подходит для прототипа и curated supervision, но не для полноценного pretraining корпуса модели такого масштаба.

## Reproducibility record

Каждый training run должен сохранять:

- git commit;
- config и CLI;
- base/teacher model revision;
- tokenizer revision;
- dataset manifest и hashes;
- seed и distributed topology;
- optimizer/scheduler;
- validation metrics;
- checkpoint hashes;
- hardware, driver и CUDA/PyTorch versions.
