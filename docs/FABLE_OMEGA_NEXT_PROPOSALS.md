# Предложения по развитию Fable-Omega

Этот документ отделяет практические следующие шаги от теоретических возможностей архитектуры. Каждый этап должен завершаться измеримым тестом.

## 1. Сначала сделать воспроизводимый baseline

Зафиксировать один маленький checkpoint и один CPU inference path:

- фиксированный prompt set;
- фиксированный seed;
- сохранённые logits на prefill и decode;
- время загрузки, prefill и decode;
- peak RSS и, для CUDA, VRAM usage;
- checksum checkpoint и tokenizer.

Без baseline невозможно понять, улучшили ли CUDA, квантизация или архитектурные механизмы качество и скорость.

## 2. Добавить schema validation для checkpoint

До первого forward pass валидировать:

- наличие `config.json`, `tokenizer.json`, `model.safetensors`;
- имена всех обязательных тензоров;
- rank и shape каждого тензора;
- согласованность `vocab_size`, `hidden_size`, attention heads и MoE параметров;
- dtype и byte size;
- отсутствие переполнения при вычислении `offset + size`;
- MXFP4 stride: 17 байт на блок из 32 значений.

Ошибку следует возвращать как структурированный отчёт с именем тензора и ожидаемым/фактическим значением.

## 3. Сделать CPU reference truth

Для каждого ядра добавить маленькие deterministic tests:

- RMSNorm;
- RoPE/SCRoPE;
- SwiGLU;
- DeltaNet/Titans update;
- GQA attention;
- top-k router;
- MXFP4 pack/decode;
- `std::expected` error paths.

Reference implementation должна работать на маленьких размерах и использовать tolerances, явно указанные в тестах.

## 4. Подключить один настоящий CUDA path

Не нужно сразу переносить весь runtime. Сначала перенести один безопасный участок:

1. device buffer для входного вектора;
2. H2D copy;
3. `gemv_mxfp4_subspace_cuda_f32`;
4. D2H copy;
5. сравнение с CPU reference;
6. проверка `cudaGetLastError()`.

После parity test можно переносить RMSNorm, SwiGLU и DeltaNet. Это даст реальное измерение ускорения и выявит проблемы с launch configuration до появления сложного scheduler-а.

## 5. Разделить модельную архитектуру и runtime backend

Ввести интерфейс вроде:

```cpp
class LinearBackend {
public:
    virtual Status gemv(TensorView weights,
                        std::span<float> out,
                        std::span<const float> input,
                        std::size_t active_dim) = 0;
    virtual ~LinearBackend() = default;
};
```

Реализации:

- `CpuLinearBackend`;
- `CudaLinearBackend`;
- позднее `CublasLtLinearBackend`.

Так можно сравнивать backend-ы на одном runtime и не смешивать архитектурную логику с переносом данных.

## 6. Ограничить память сессии

Ввести явные лимиты:

- `max_context_tokens`;
- `max_browser_observations`;
- `max_snapshot_bytes`;
- `max_tool_calls_per_turn`;
- `max_kv_bytes`.

При достижении лимита runtime должен вернуть структурированный статус `ContextLimit` или запустить compaction. Не следует позволять `std::vector` кэшей расти без верхней границы.

## 7. Усилить browser gateway до запуска сети

До разрешения Internet access реализовать:

- URL allowlist/denylist;
- private IP и metadata blocking;
- DNS rebinding protection;
- redirect validation;
- timeout и response-size limits;
- отдельный Chrome profile;
- `eval_js` disabled by default;
- audit log;
- stale `@eN` detection.

Лучше возвращать structured tool result, чем добавлять сырые строки к `final_answer`.

## 8. Чётче разделить neural и symbolic claims

Symbolic shield может гарантировать только те инварианты, которые реально формализованы правилами. Для каждого сертификата нужно хранить:

- правило, которое сработало;
- факты-посылки;
- изменённые logits или выбранный оператор;
- источник данных;
- timestamp/step.

`DEDUCTIVELY_PROVEN` не должен означать, что весь ответ модели доказан. Он должен означать, что конкретное проверенное утверждение прошло конкретный набор правил.

## 9. Минимальный набор benchmark-ов

Рекомендуемые измерения:

- perplexity/logit parity против reference model;
- exact match на synthetic memory retrieval;
- MXFP4 reconstruction MSE;
- CPU vs CUDA kernel error;
- tokens/s отдельно для prefill и decode;
- time-to-first-token;
- peak VRAM/RAM;
- browser policy false positives/false negatives;
- tool-call success rate;
- число заблокированных опасных действий.

Теоретические показатели вроде «эквивалентного числа параметров» следует показывать только рядом с фактическими benchmark-ами и маркировать как estimate.

## Приоритет реализации

```text
P0  checkpoint schema validation + CPU tests + baseline
P1  CUDA GEMV parity + CUDA error handling
P1  browser network policy + eval_js restrictions
P2  full CUDA TransformerBlock + KV-cache
P2  real CDP accessibility/action mapping
P3  FP8 KV-cache + cublasLt/CUTLASS
P3  MoE expert offload and async prefetch
P4  MTP, BSMR, FTTLA and HTTP/SSE agent API
```
