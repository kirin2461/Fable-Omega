# Teacher и distillation в Fable-Omega

## Цель

Teacher pipeline передаёт Fable-Omega знания и поведение через проверяемые артефакты. Он не предполагает копирование закрытых весов и не превращает внешний checkpoint в совместимый runtime checkpoint.

## Роли

### Engineering teacher

Генерирует и разбирает задачи по C++23, CUDA, Debian, data formats, MoE, browser security, debugging, planning и tool use. Такие outputs проходят verifier перед добавлением в SFT/DPO corpus.

### Nemotron 3.5 VL

Используется для visual grounding, screenshots, UI state, browser observations и multimodal trajectories. Visual labels также требуют consistency checks.

### Локальный teacher

Если модель доступна локально, можно сохранять:

- top-k logits;
- hidden states;
- sampled responses;
- reasoning/tool trajectories;
- chosen/rejected scores.

Только первые два пункта являются прямыми soft-target signals. Текстовая synthetic запись — hard supervision и должна быть так помечена.

## Форматы supervision

```text
hard SFT       prompt -> verified response
preference DPO prompt -> chosen/rejected + reason
logit KD       input -> teacher top-k/full logits + temperature
hidden KD      input -> selected teacher layers + mapping metadata
trajectory     observations -> tool actions -> verified outcomes
```

Direct tensor merge с Qwen, Nemotron или другой несовместимой архитектурой не допускается без доказанного shape/name/layout mapping. Для собственной архитектуры предпочтителен distillation.

## Pipeline записи

```text
raw task
  -> teacher output
  -> provenance and license metadata
  -> domain labeling
  -> task-specific verifier
  -> deduplication
  -> train/validation split
  -> manifest with hash
  -> SFT/DPO/KD loader
```

## Проверка

- code: compiler, unit tests, ASan/UBSan;
- CUDA: compile, launch checks, CPU parity;
- browser: URL policy, SSRF policy, mock CDP, action result;
- math: deterministic checker or explicit reviewed status;
- architecture: compare against current code and mark proposal vs implemented;
- safety: prompt injection and dangerous tool-call cases.

Rejected DPO answer должен быть неправилен по конкретной причине: false claim, unsafe action, incompatible checkpoint, missing validation или incorrect calculation. Не следует создавать rejected text только как случайную бессмыслицу.

## Provenance

Минимальные поля:

```json
{
  "teacher": "engineering|nemotron_vl|local_model",
  "teacher_revision": "...",
  "source_type": "generated|local_logits|trajectory|human_review",
  "license": "...",
  "domain": "...",
  "verification_status": "verified|reviewed|synthetic|unverified",
  "verifier_version": "..."
}
```

Не сохраняйте API keys, cookies, private URLs, access tokens или пользовательские персональные данные.

## Ограничения

Teacher quality не равна истине. Синтетическое покрытие может быть узким, repetitive или содержать одинаковые ошибки. Перед масштабированием нужны held-out validation sets, contamination checks и сравнение с независимым baseline.

Teacher data не заменяет большой pretraining corpus. Curated SFT/DPO улучшает навыки и поведение, но не создаёт автоматически базовые знания и scaling properties модели 60–120B.

## Рекомендуемый порядок

1. зафиксировать schema и manifest;
2. проверить 100–1000 записей на каждом домене;
3. измерить deduplication и verifier pass rate;
4. провести маленький SFT/DPO run;
5. сравнить held-out metrics;
6. только затем добавлять локальные logits/hidden states и распределённое обучение.
