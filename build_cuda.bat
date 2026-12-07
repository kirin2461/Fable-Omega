@echo off
setlocal
set "PATH=C:\Windows\System32;C:\Windows;C:\Windows\System32\Wbem"
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set "PATH=C:\Users\BLy\Desktop\fable-infer\.venv\Scripts;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;%PATH%"
set "CUDAToolkit_ROOT=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
set "CMAKE_CUDA_COMPILER=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe"
if exist build rmdir /s /q build
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DFABLE_USE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_MAKE_PROGRAM="C:\Users\BLy\Desktop\fable-infer\.venv\Scripts\ninja.exe"
if errorlevel 1 exit /b 1
cmake --build build -j 8