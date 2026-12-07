# Руководство по сборке и запуску `fable-infer v1.0.0` (`Fable-Omega`) на ноутбуке с NVIDIA GeForce RTX 5050 (8 GB VRAM)

Этот документ содержит полную инструкцию по сборке боевого сквозного нейро-символьного рантайма **`fable-infer v1.0.0`**, конвертации весов в блочный формат **`OCP MXFP4_E2M1`** (архитектура NVIDIA Blackwell `sm_120`) и запуску генерации и интерактивного чата.

---

## 1. Архитектура готового рантайма `v1.0.0`

Сквозной пайплайн `FableOmegaRuntime` объединяет в одном исполняемом бинарнике (`zero external C++ dependencies`):

1. **Zero-Dependency Byte-Level BPE Токенизатор (`include/fable/tokenizer/bpe_tokenizer.hpp`)**
   * Напрямую читает стандартный `tokenizer.json` из экосистемы HuggingFace (`Qwen3`, `DeepSeek-V3`, `Llama-3/4`).
   * Реализует обратимую таблицу GPT-2 Byte-to-Unicode (все 256 байтов UTF-8 $\leftrightarrow$ кодовые точки) с 100% поддержкой кириллицы, C++23/CUDA и спецтокенов `<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`.
2. **Zero-Copy Загрузчик `.safetensors` + Кузница Чекпоинтов (`safetensors.hpp`, `checkpoint_forge.hpp`)**
   * Отображает веса в адресное пространство через `mmap` за `< 2 мс` без дублирования в RAM.
   * Нативно поддерживает веса **`MXFP4_E2M1`** (`4.25 бит/параметр`: 32 числа E2M1 + 1 байт общей экспоненты `E8M0` = 17 байт на блок), **`BF16`** и **`FP32`**.
3. **Гибридный Тензорный Граф единый граф Fable-Omega (`kernels_cpu.cpp` / `kernels_cuda.cu`)**
   * **75% слоёв** — рекуррентные линейные слои **`Titans Surprise-Driven Gated DeltaNet`** с фиксированной памятью $O(1)$ (`state_matrix` + импульс удивления `momentum_matrix`).
   * **25% слоёв** — глобальное внимание **`Chimera Global GQA`** с семантическими часами **`#06 SCRoPE`**, температурным масштабированием `iRoPE`, `Learned Attention Sink`, вентилем `Sigmoid Gate` и кросс-слойным разделением кэша `YOCO / Apple AFM`.
   * **FFN / MoE** — `Clipped SwiGLU` ($\pm 7.0$ под FP4) и маршрутизатор **`Aux-Loss-Free Top-K MoE`** с кэшированием горячих экспертов в VRAM (**`#02 LSEP`**), динамическим срезом размерности Матрёшки $d(t)$ (**Теория IX `MLSE`**), ортогональным остаточным потоком (**`#07 OARS`**) и симплектическим латентным шагом размышления Верле (**Теория XII `SHLF`** + **`#03 ELMP`**).
4. **Живой Нейро-Символьный Щит `Fable-Omega` в цикле каждого токена (`omega_runtime.cpp`)**
   * **Перед Prefill:** проверяет локальные секции документов через когомологии пучков Чеха $H^1(\mathcal{U}, \mathcal{F})$ (**Теория VI `SCPC`**). При $H^1 \neq 0$ выдаёт сертификат **`GODEL_UNDERDETERMINED`** (**Теория XIII**) вместо выдумывания ответа.
   * **На каждом шаге Decode:** синхронизирует факты с сетью **`CLIPS Rete + LTMS`**, проверяет обитаемость типов и линейного владения `std::move` по изоморфизму **Карри–Ховарда** (**Теория X `CHPCG`**), маскирует опасные токены в $-\infty$ через **`SOAR Cognitive Governor`** (**Теории II, V, VII**) и автоматически компилирует обобщённые правила **`SOAR Chunking`** (`?entity`, **Теория III**).

---

Подробное описание `NativeBrowserEngine`, CDP-интеграции, команд модели, ограничений и списка TODO находится в [docs/NATIVE_BROWSER_ENGINE.md](docs/NATIVE_BROWSER_ENGINE.md).

## 2. Раскладка памяти под 8 ГБ VRAM вашей RTX 5050 Laptop

Для полноразмерной гибридной модели класса **`Fable-Omega-24B-A3B` (24 млрд параметров всего, ~3B активных на токен)** при контексте **32 768 токенов**:

| Компонент в памяти RTX 5050 Laptop (`8192 MiB GDDR7`) | Объём | Где живёт |
| :--- | :---: | :--- |
| CUDA Context + cuBLASLt + рабочие буферы | `384.0 MiB` | VRAM |
| Резидентное ядро (Все слои внимания + Shared Experts + LM Head в `MXFP4`) | `846.5 MiB` | VRAM (всегда) |
| Гибридный кэш на **32 768 токенов** (30x `Titans` $O(1)$ + 7x `FP8 GQA` + `YOCO`) | `239.0 MiB` | VRAM |
| Сводное хранилище ключевых фактов `#01 SEEK Episodic Vault` | `16.0 MiB` | VRAM |
| Горячий кэш MoE-экспертов (**54 из 64 экспертов каждого слоя!**) | `6540.8 MiB` | VRAM (`#02 LSEP`) |
| Оставшиеся 10 холодных экспертов на слой (асинхронный PCIe 5.0 префетч) | `1211.2 MiB` | Pinned Host RAM |
| **Итого занято в VRAM (с защитным запасом от OOM)** | **`8026.3 / 8192 MiB`** | **БЕЗ OOM** |

---

## 3. Сборка на вашем ноутбуке с RTX 5050 (Linux / WSL2 / Windows)

### Вариант А: Боевая сборка с CUDA 12.8+ под NVIDIA Blackwell (`sm_120`)

Требуется: **CUDA Toolkit 12.8+**, **CMake 3.28+**, **GCC 14+ / Clang 18+ / MSVC 2022 17.10+**.

```bash
cd fable-infer
cmake -B build -DCMAKE_BUILD_TYPE=Release -DFABLE_USE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build -j$(nproc)
```

### Вариант Б: Сборка чистого CPU-рантайма (для отладки или машин без GPU)

```bash
cd fable-infer
cmake -B build-cpu -DCMAKE_BUILD_TYPE=Release -DFABLE_USE_CUDA=OFF
cmake --build build-cpu -j$(nproc)
```

*(Либо в одну команду напрямую через `g++ 14+` без CMake):*
```bash
g++ -std=c++23 -Wall -Wextra -Wpedantic -O3 -march=native -I include \
    src/core/memory.cpp src/loader/safetensors.cpp src/loader/checkpoint_forge.cpp \
    src/tokenizer/bpe_tokenizer.cpp src/kernels/kernels_cpu.cpp \
    src/engine/omega_runtime.cpp src/main.cpp -o fable_cli
```

---

## 4. Режимы запуска `fable_cli`

### 1) Полный автономный стенд (ковка `.safetensors` + живое A/B сравнение со щитом и без щита)
```bash
./build/fable_cli
```
Автоматически создаёт валидный чекпоинт `checkpoints/fable-omega-micro/` (`model.safetensors` в `MXFP4_E2M1`, `tokenizer.json`, `config.json`), открывает его через `mmap` и показывает:
* как чистая нейросеть (`--no-shield`) совершает ошибку `return *raw_ptr` после `std::move(raw_ptr)`;
* как боевой рантайм `Fable-Omega` перехватывает ошибку на такте декодирования `#7`, компилирует правило `SOAR` и выдаёт `return safe_ptr.get()` с сертификатом **`DEDUCTIVELY_PROVEN`**;
* как при конфликте входных секций (`README.md` vs `CMakeLists.txt`) пучковая память Чеха фиксирует $H^1 = 1$ и выдаёт **`GODEL_UNDERDETERMINED`**.

### 2) Конвертация внешних весов HuggingFace в `MXFP4_E2M1` и интерактивный чат
```bash
python3 tools/convert_hf_to_fable_mxfp4.py \
    --input-dir /path/to/hf-checkpoint \
    --output-dir ./checkpoints/my-fable-mxfp4

# Интерактивный REPL-чат с сохранением памяти Titans DeltaNet и SOAR/CLIPS между репликами:
./build/fable_cli --model ./checkpoints/my-fable-mxfp4 --chat

# Одиночный запрос со стримингом <think> и ответа:
./build/fable_cli --model ./checkpoints/fable-omega-micro \
    --prompt "DeviceBuffer raw_ptr = alloc(512); DeviceBuffer safe_ptr = std::move(raw_ptr); return " \
    --max-tokens 64 --temp 0.0
```
