# Сборка fable-infer на Debian

Требуется Debian 12 или новее, CMake 3.28+ и компилятор с поддержкой C++23. Ninja рекомендуется, но скрипт автоматически использует `Unix Makefiles`, если Ninja не установлен. Для CUDA нужен NVIDIA-драйвер и CUDA Toolkit 12.8+.

## Установка CPU-зависимостей

```bash
sudo apt update
sudo apt install -y build-essential cmake ninja-build
```

## CPU-сборка

```bash
chmod +x build_debian.sh
./build_debian.sh --cpu
```

Результат: `build/fable_cli`.

## CUDA-сборка

Проверьте Toolkit:

```bash
nvcc --version
nvidia-smi
```

Для RTX 50-series Blackwell с CUDA 12.8+:

```bash
./build_debian.sh --cuda --arch 120
```

Если используется карта с архитектурой `sm_89` или Toolkit старше 12.8:

```bash
./build_debian.sh --cuda --arch 89
```

Скрипт сам создаёт каталог `build`, конфигурирует CMake через Ninja, собирает Release-бинарник и выполняет `--help` и `--verify-25`.

## Запуск

```bash
./build/fable_cli
./build/fable_cli --model ./checkpoints/fable-omega-micro --prompt "return " --max-tokens 32 --temp 0
./build/fable_cli --model ./checkpoints/fable-omega-micro --chat
```

На Debian загрузчик `.safetensors` использует `mmap`. Windows SDK и PowerShell-скрипты для Debian не нужны.

## Ручная сборка

CPU:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DFABLE_USE_CUDA=OFF
cmake --build build --parallel
```

CUDA:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DFABLE_USE_CUDA=ON -DFABLE_CUDA_ARCHITECTURES=120
cmake --build build --parallel
```
