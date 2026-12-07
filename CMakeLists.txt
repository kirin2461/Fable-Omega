cmake_minimum_required(VERSION 3.28)

project(fable_infer
    VERSION 1.0.0
    DESCRIPTION "Fable-Omega C++23 + CUDA Blackwell Neuro-Symbolic LLM & MoE Inference Engine"
    LANGUAGES CXX
)

option(FABLE_USE_CUDA "Enable NVIDIA CUDA backend (requires CUDA Toolkit 12.4+)" OFF)
set(FABLE_CUDA_ARCHITECTURES "" CACHE STRING "CUDA architectures, e.g. 120 or 89-real;89-virtual")

# --- Хост-компилятор: строгий C++23 ---
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(FABLE_SOURCES
    src/core/memory.cpp
    src/loader/safetensors.cpp
    src/loader/checkpoint_forge.cpp
    src/tokenizer/bpe_tokenizer.cpp
    src/kernels/kernels_cpu.cpp
    src/browser/browser_engine.cpp
    src/engine/omega_runtime.cpp
    src/main.cpp
)

if(FABLE_USE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit 12.4 REQUIRED)

    # For RTX 50-series Blackwell use architecture 120 (CUDA 12.8+).
    # Older toolkits use an sm_89 fallback unless explicitly overridden.
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
        if(FABLE_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES "${FABLE_CUDA_ARCHITECTURES}")
        elseif(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8")
            # RTX 50-series Blackwell. Override with -DFABLE_CUDA_ARCHITECTURES=89
            # when using an older GPU or a CUDA toolkit without sm_120 support.
            set(CMAKE_CUDA_ARCHITECTURES 120)
        else()
            message(WARNING "CUDA < 12.8 detected (${CUDAToolkit_VERSION}); using sm_89 PTX+SASS fallback.")
            set(CMAKE_CUDA_ARCHITECTURES "89-real;89-virtual")
        endif()
    endif()

    # Важный трюк: внутри .cu файлов используем C++20 для максимальной стабильности nvcc,
    # в то время как весь .cpp код движка компилируется в чистом C++23!
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)

    list(APPEND FABLE_SOURCES src/kernels/kernels_cuda.cu)
endif()

add_executable(fable_cli ${FABLE_SOURCES})

target_include_directories(fable_cli PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if(MSVC)
    target_compile_options(fable_cli PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4 /utf-8 /O2>)
else()
    target_compile_options(fable_cli PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic -O3 -march=native>)
endif()

if(FABLE_USE_CUDA)
    target_compile_definitions(fable_cli PRIVATE FABLE_ENABLE_CUDA=1)
    target_compile_options(fable_cli PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr --use_fast_math -lineinfo>
    )
    target_link_libraries(fable_cli PRIVATE
        CUDA::cudart
        CUDA::cublas
        CUDA::cublasLt
    )
endif()
