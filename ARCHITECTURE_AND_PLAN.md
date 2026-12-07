# Архитектура и План разработки `fable-infer` (C++23 + CUDA Blackwell)

## 1. Аппаратный профиль: NVIDIA RTX 5050 Laptop (8 ГБ VRAM) и что он меняет

Ваша видеокарта — **RTX 5050 Laptop (8 GB GDDR6/GDDR7, архитектура NVIDIA Blackwell, Compute Capability `sm_120`)**. Это даёт огромные козыри, но накладывает жёсткий лимит по памяти:

### Главные козыри Blackwell (`sm_120`):
1. **Tensor Cores 5-го поколения с аппаратным FP8 (`e4m3` / `e5m2`) и NVFP4 (`e2m1`):** В отличие от старых карт, ваша RTX 5050 умеет перемножать матрицы в 8-битном и **нативном 4-битном (FP4)** форматах на аппаратном уровне! Это удваивает и учетверяет эффективную скорость и позволяет вмещать гораздо более умные модели в 8 ГБ.
2. **CUDA 12.8+:** Требуется **CUDA Toolkit 12.8 или новее** (более старые `nvcc` не знают флаг `-arch=sm_120`).
3. **Тонкость с C++23 и `nvcc`:** Хост-компилятор (MSVC 2022 17.12+ на Windows или GCC 13/14 / Clang 18+ на Linux/WSL2) полностью поддерживает C++23 (`std::expected`, `std::mdspan`, `std::print`), но сам `nvcc` внутри `.cu`-файлов лучше ограничивать стандартом C++20. Поэтому мы **строго разделяем**:
   - `.hpp` / `.cpp` — чистый современный **C++23** (движок, память, `Safetensors`, планировщик, сэмплер, reasoning-парсер).
   - `.cuh` / `.cu` — чистый **CUDA C++** с тонкими C++/extern лаунчерами ядер без тяжёлых C++23 заголовков внутри `.cu`.

---

## 2. Математика памяти: Какие модели влезут в 8 ГБ VRAM и как получить «уровень Opus/Fable»?

Из **8.0 ГБ (8192 МБ)** видеопамяти ОС (Windows 11 / DWM / браузер) забирает ~0.8–1.2 ГБ (в Linux или WSL2 с выключенным GUI — ~0.3 ГБ). Под наш движок чистыми остаётся **~6.8 – 7.2 ГБ VRAM**.

Как распределить этот бюджет, чтобы получить максимум интеллекта:

| Класс модели | Формат весов | Вес модели в VRAM | KV-Cache (32k контекст, GQA + FP8) | Влезет целиком в 8 ГБ VRAM? | Назначение в вашем проекте |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **1.5B – 3B** *(Qwen2.5/3-1.5B, Llama-3.2-3B)* | **BF16** (без сжатия) | 3.0 – 6.0 ГБ | 0.5 – 0.8 ГБ | **ДА (150+ tok/s)** | **Этап 1–2:** Отладка движка, сверка логитов с PyTorch, модель-черновик для Speculative Decoding |
| **7B – 8B Reasoning** *(DeepSeek-R1-Distill-8B, Qwen3-8B)* | **INT4 / NVFP4** | ~4.6 ГБ | ~0.9 ГБ (FP8 KV) | **ДА (70–100 tok/s)** | **Этап 3:** Основная быстрая локальная модель с глубоким `<think>` рассуждением |
| **14B Reasoning** *(Qwen3-14B / Phi-4-Reasoning)* | **NVFP4 / IQ4_XS** | ~7.6 ГБ | Гибрид (3–4 слоя в RAM) | **Частичный offload** | Максимум для плотной (dense) модели на 8 ГБ |
| **30B-A3B MoE** *(Qwen3-30B-A3B — 30 млрд параметров, активны только 3 млрд!)* | **INT4 / FP4 + Expert Offload в DDR5 RAM** | Горячие слои Attention + Shared Experts в **VRAM (5.5 ГБ)**, холодные роутируемые эксперты в **Pinned DDR5 RAM** | ~0.8 ГБ в VRAM | **ДА! (25–45 tok/s)** | **Этап 4–5 (Главная цель!):** Секретное оружие для 8 ГБ VRAM! Качество 30B+ модели при вычислениях как у 3B! |

> **Инженерный инсайт №1 под вашу RTX 5050:** Чтобы получить интеллект высокого класса на 8 ГБ ноутбуке, наша главная архитектурная фишка — **MoE Hybrid VRAM+RAM Execution + FP8 KV-Cache + Extended Thinking (`<think>`)**. В MoE-модели на 30 млрд параметров для каждого слова работает всего ~3 млрд параметров (1.5 ГБ весов!). Attention и KV-Cache живут в быстрой VRAM вашей RTX 5050, а редкие эксперты подтягиваются асинхронно по PCIe Gen4/Gen5 через `cudaHostAllocMapped` (Pinned Memory).

---

## 3. Структура стартового проекта `fable-infer` (Stage 1)

Мы сразу закладываем промышленную структуру директорий без «спагетти-кода»:

```text
fable-infer/
├── CMakeLists.txt                     # Сборка C++23 + CUDA (sm_120 Blackwell) + режим CPU-fallback
├── ARCHITECTURE_AND_PLAN.md           # Этот архитектурный документ и дорожная карта
├── include/fable/
│   ├── core/
│   │   ├── status.hpp                 # Обработка ошибок на C++23 std::expected<T, Error> (без исключений!)
│   │   ├── dtype.hpp                  # Типы данных: FP32, FP16, BF16, FP8_E4M3, NVFP4_E2M1, INT4
│   │   ├── memory.hpp                 # RAII-аллокаторы: DeviceBuffer (VRAM) и PinnedHostBuffer (Zero-Copy RAM)
│   │   └── tensor.hpp                 # Неблокирующий Tensor + вьюхи в стиле std::span / mdspan
│   ├── loader/
│   │   └── safetensors.hpp            # Zero-copy mmap парсер формата .safetensors (HuggingFace)
│   ├── kernels/
│   │   └── kernels.cuh                # Чистый интерфейс запуска CUDA-ядер (RMSNorm, RoPE, SwiGLU, GEMV)
│   └── model/
│       ├── config.hpp                 # Конфигурация Transformer / MoE / GQA / Reasoning
│       └── reasoning_stream.hpp       # Потоковый парсер фазы мышления <think>...</think> и бюджета токенов
├── src/
│   ├── core/
│   │   └── memory.cpp                 # Реализация управления памятью CUDA Runtime / CPU Fallback
│   ├── loader/
│   │   └── safetensors.cpp            # Парсер заголовка JSON и mmap-отображение тензоров с диска
│   ├── kernels/
│   │   ├── kernels_cpu.cpp            # Эталонные CPU-реализации ядер (для сверки точности и тестов без GPU)
│   │   └── kernels_cuda.cu            # Боевые CUDA-ядра с warp-shuffle редукцией и kernel fusion
│   └── main.cpp                       # Демонстрационный пайплайн Stage 1 + самотестирование всех узлов
└── tools/
    └── generate_dummy_safetensors.py  # Скрипт генерации тестового .safetensors для мгновенной проверки
```

---

## 4. Дорожная карта по спринтам (ваш чек-лист)

- [x] **Спринт 1 (Готово в этом каркасе):**
  - Система сборки CMake под C++23 и Blackwell `sm_120`.
  - Обработка ошибок без исключений через `std::expected`.
  - Управление VRAM и Pinned Host Memory (RAII), класс `Tensor` с поддержкой квантованных типов (включая `FP8_E4M3` и `NVFP4`).
  - Zero-copy загрузчик `.safetensors` через `mmap` (Linux/WSL2) и `CreateFileMapping` (Windows).
  - Первые базовые вычислительные ядра (`RMSNorm`, `RoPE`, fused `SwiGLU`) на CUDA + эталон на CPU для unit-тестов.
  - Потоковый фильтр рассуждений `ReasoningStreamParser` (`<think>...</think>`).
- [ ] **Спринт 2 (Первые слова из Qwen2.5-1.5B / Qwen3-1.7B):**
  - Обёртка над `cublasLt` для матричного умножения (`Linear` слой).
  - Подключение `tokenizers-cpp` (или лёгкого BPE на 300 строк C++23).
  - Сборка полного `TransformerBlock` (RMSNorm -> QKV Proj -> RoPE -> GQA Attention с KV-Cache -> Out Proj -> RMSNorm -> SwiGLU MLP).
  - Генерация первого осмысленного диалога на RTX 5050 в `BF16`.
- [ ] **Спринт 3 (Оптимизация под 8 ГБ VRAM и Blackwell):**
  - Перевод **KV-Cache в `FP8_E4M3`** (экономит 50% памяти контекста почти без потери точности!).
  - Квантование весов `INT4 (AWQ)` и нативный `FP8` / `NVFP4` через Tensor Cores 5-го поколения (`CUTLASS 3.8+`).
  - Подключение **FlashInfer** и захват шага генерации в **`cudaGraphExec_t`**.
- [ ] **Спринт 4 (MoE 30B-A3B + Reasoning + Tool Use):**
  - Реализация `MoELayer` с асинхронной подкачкой экспертов из Pinned DDR5 через отдельный `cudaStream_t` (пока GPU считает Attention, нужные эксперты следующего слоя уже летят по PCIe!).
  - Структурный JSON-декодинг для вызова инструментов (агентный режим).
  - Локальный HTTP SSE сервер (`/v1/messages` / `/v1/chat/completions`).

---

## 5. Как собирать у вас на ноутбуке с RTX 5050

Рекомендуемая среда на ноутбуке с Windows — **WSL2 (Ubuntu 24.04)** (в WSL2 `mmap`, Linux-тулчейн GCC 14, `FlashInfer` и `CUTLASS` работают несравнимо проще и быстрее в сборке, чем под нативным MSVC, при 99% производительности GPU!). Также поддерживается и нативный Windows.

```bash
# В WSL2 / Linux с установленным CUDA Toolkit 12.8+:
cmake -B build -DCMAKE_BUILD_TYPE=Release -DFABLE_USE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build -j$(nproc)
./build/fable_cli
```
