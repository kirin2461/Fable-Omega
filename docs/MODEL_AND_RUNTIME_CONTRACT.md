# Контракт модели и runtime Fable-Omega

Этот документ фиксирует границу между форматом артефакта, архитектурой модели и backend-ом исполнения.

## Уровни совместимости

Checkpoint совместим с Fable-Omega только если одновременно совпадают:

1. container format и manifest;
2. tokenizer, special tokens и chat template;
3. architecture kind и конфигурация слоёв;
4. tensor names, shapes, rank и dtype;
5. layout/scale rules для quantized tensors;
6. runtime capabilities конкретной сборки.

`.safetensors` — это контейнер. Он не доказывает совместимость архитектуры.

## Обязательный manifest

Для production-like checkpoint нужен manifest с полями:

```json
{
  "schema_version": 1,
  "model_name": "fable-omega-prototype",
  "architecture": "native_loop|dense|moe",
  "tokenizer": {
    "path": "tokenizer.json",
    "revision": "...",
    "sha256": "...",
    "vocab_size": 65536
  },
  "tensors": [
    {
      "name": "model.embed_tokens.weight",
      "shard": "model-00001.bin",
      "dtype": "BF16",
      "shape": [65536, 2048],
      "offset": 0,
      "nbytes": 268435456,
      "sha256": "..."
    }
  ]
}
```

Перед первым forward runtime обязан проверить JSON, обязательные поля, overflow в `offset + nbytes`, размер shape, dtype, alignment и наличие всех tensors, которые требует architecture adapter.

## Dtype policy

- `FP32` и `BF16` применяются как reference/high-precision paths.
- `MXFP4_E2M1` является текущим экспериментальным блочным форматом в части converter/runtime workflow.
- `MXFP6` пока не является поддержанным interoperable форматом.

До реализации MXFP6 нужно зафиксировать отдельную спецификацию:

- E3M2 или E2M3 element encoding;
- block size;
- scale encoding;
- scale granularity;
- bit order и byte packing;
- padding для неполного блока;
- accumulation dtype;
- outlier policy;
- endian и version marker;
- CPU reference decoder и round-trip vectors.

Нельзя вычислять размер MXFP6 только как `elements * 6 / 8`: scale и padding являются частью wire format.

## Backend contract

Архитектурный код не должен знать, выполняется ли linear operation на CPU или CUDA. Нужен backend contract с одинаковыми входами, статусами и правилами синхронизации.

Минимальные требования CUDA backend:

- явно выделенные device buffers;
- H2D/D2H transfers или device resident path;
- stream ownership;
- `cudaGetLastError()` после launch;
- synchronization/event перед чтением результата;
- CPU reference parity test;
- измерение latency, throughput и peak memory.

Наличие `kernels_cuda.cu` или успешной CMake-сборки не является доказательством CUDA inference.

## Parameter accounting

Для MoE отдельно публикуются:

```text
total = shared parameters + sum(all routed experts)
active/token = shared parameters used by token
              + router
              + selected experts
              + embeddings/head contribution as defined
```

Методика подсчёта должна быть зафиксирована до benchmark-а. `top_k * expert_size` недостаточно, если в токен также работают shared layers, attention, router и output head.

## Checkpoint classes

- Micro checkpoints могут быть embedded или generated для smoke tests.
- Большие checkpoints должны быть sharded binary/mmap bundles.
- Expert shards должны иметь manifest, checksum и version.
- Optimizer/RNG/dataloader state хранится отдельно в training checkpoint.

## Error semantics

Ошибки loader-а и backend-а должны быть структурированными и включать:

- category/code;
- tensor name или operation;
- expected и actual value;
- file/shard и offset при необходимости;
- recoverability.

Нельзя молча заменять отсутствующий tensor случайным значением или fallback-ом, который скрывает несовместимость.
