#Requires -Version 5.1
<#
  fable-infer\run_fable_win11.ps1
  Единый пульт управления Fable-Omega для ноутбука на Windows 11:
    • ОС  : Windows 11 (UTF-8 консоль без сбоев cp1251)
    • APU : AMD Ryzen 7 260 (8C/16T Zen 4 AVX-512 + 16 TOPS XDNA NPU + Radeon 780M iGPU)
    • GPU : NVIDIA GeForce RTX 5050 Laptop (8 192 MiB GDDR7, Blackwell sm_120)
    • RAM : 16 ГБ DDR5/LPDDR5X

  Примеры запуска в PowerShell (в папке fable-infer):
    .\run_fable_win11.ps1 -Action Audit
    .\run_fable_win11.ps1 -Action SyncOpenCode
    .\run_fable_win11.ps1 -Action BuildCpp
    .\run_fable_win11.ps1 -Action EvolveRsi
    .\run_fable_win11.ps1 -Action TrainNative16B
#>

param(
    [ValidateSet("Audit", "SyncOpenCode", "StartChromeCdp", "BuildCpp", "EvolveRsi", "TrainNative13B", "TrainNative15B")]
    [string]$Action = "Audit"
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONIOENCODING = "utf-8"

Set-Location -Path $PSScriptRoot

function Find-PythonWin11 {
    # Приоритет 1: CPython 3.12 в uv (совместим с колёсами PyTorch cu128 под RTX 5050 sm_120!)
    $uvPy = Get-ChildItem -Path "$env:APPDATA\uv\python" -Filter "python.exe" -Recurse -ErrorAction SilentlyContinue |
            Where-Object { $_.FullName -match "3\.12" } | Select-Object -First 1
    if ($uvPy) { return $uvPy.FullName }

    # Приоритет 2: системные установки CPython (игнорируя заглушку Microsoft Store WindowsApps\python.exe с кодом 9009!)
    foreach ($cand in @("C:\Python312\python.exe", "C:\Python313\python.exe", "C:\Python315\python.exe")) {
        if (Test-Path $cand) { return $cand }
    }
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd -and ($cmd.Source -notmatch "WindowsApps")) {
        return $cmd.Source
    }
    throw "Настоящий интерпретатор Python не найден (в PATH только заглушка WindowsApps\python.exe)!"
}

function Find-CppCompilerWin11 {
    foreach ($name in @("clang++", "g++")) {
        $cmd = Get-Command $name -ErrorAction SilentlyContinue
        if ($cmd) { return $cmd.Source }
    }
    $candidates = @(
        "C:\Program Files\LLVM\bin\clang++.exe",
        "C:\msys64\ucrt64\bin\g++.exe",
        "C:\msys64\mingw64\bin\g++.exe",
        "C:\mingw64\bin\g++.exe"
    )
    # Автопоиск локального MinGW-w64 g++.exe внутри vcpkg\downloads\tools\perl\*\c\bin
    $vcpkgGpp = Get-ChildItem -Path "$env:USERPROFILE\Desktop" -Filter "g++.exe" -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($vcpkgGpp) { $candidates = @($vcpkgGpp.FullName) + $candidates }

    foreach ($c in $candidates) {
        if (Test-Path $c) {
            $env:PATH = (Split-Path $c) + ";" + $env:PATH
            return $c
        }
    }
    Write-Host "[Подсказка Win11] Компилятор C++23 ещё не в PATH. Чтобы поставить одной командой в Windows 11, выполните:" -ForegroundColor Yellow
    Write-Host "  winget install -e --id BrechtSanders.WinLibs.POSIX.UCRT" -ForegroundColor Cyan
    throw "Компилятор C++ не найден (для обучения Python/PyTorch и генерации датасетов он НЕ требуется — нужен только для сборки fable_cli.exe)."
}

function Sync-OpenCodeTempDataset {
    $openCodeDir = Join-Path $env:TEMP "opencode\dataset_out"
    $localOut = Join-Path $PSScriptRoot "dataset_out"
    if (-not (Test-Path $localOut)) {
        New-Item -ItemType Directory -Path $localOut | Out-Null
    }
    if (Test-Path $openCodeDir) {
        Write-Host "[Win11 Sync] Обнаружена папка кузницы OpenCode: $openCodeDir" -ForegroundColor Cyan
        foreach ($fname in @("sft_verified_gold.jsonl", "dpo_compiler_pairs.jsonl")) {
            $srcFile = Join-Path $openCodeDir $fname
            $dstFile = Join-Path $localOut $fname
            if (Test-Path $srcFile) {
                Copy-Item -Path $srcFile -Destination $dstFile -Force
                $lines = (Get-Content $dstFile -Encoding UTF8 | Measure-Object -Line).Lines
                Write-Host "  -> Синхронизирован $fname ($lines строк)" -ForegroundColor Green
            }
        }
    } else {
        Write-Host "[Win11 Sync] Папка $openCodeDir пока не создана (тренер также проверяет её автоматически)." -ForegroundColor Yellow
    }
}

switch ($Action) {
    "SyncOpenCode" {
        Sync-OpenCodeTempDataset
    }
    "StartChromeCdp" {
        $chromeCandidates = @(
            "C:\Program Files\Google\Chrome\Application\chrome.exe",
            "C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
            "$env:LOCALAPPDATA\Google\Chrome\Application\chrome.exe"
        )
        $chromeExe = $chromeCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
        if (-not $chromeExe) {
            throw "Google Chrome (chrome.exe) не найден по стандартным путям!"
        }
        $agentProfile = Join-Path $env:TEMP "fable_chrome_agent_profile"
        New-Item -ItemType Directory -Force -Path $agentProfile | Out-Null
        Start-Process -FilePath $chromeExe -ArgumentList @(
            "--headless=new",
            "--disable-gpu",
            "--disable-software-rasterizer",
            "--disable-extensions",
            "--disable-background-networking",
            "--disable-sync",
            "--no-first-run",
            "--user-data-dir=`"$agentProfile`"",
            "--remote-debugging-port=9222",
            "about:blank"
        )
        Write-Host "[OK] Изолированный Google Chrome для LLM запущен на порту 9222 (0 MiB VRAM, не трогает твой открытый Chrome!)." -ForegroundColor Green
    }
    "Audit" {
        $pyExe = Find-PythonWin11
        Write-Host "[Win11 Python] Используется: $pyExe" -ForegroundColor Cyan
        Sync-OpenCodeTempDataset
        & $pyExe tools\fable_voice_browser_hub.py --scale all
        & $pyExe train_fable_native_from_scratch.py --dry-run
    }
    "BuildCpp" {
        $cxx = Find-CppCompilerWin11
        Write-Host "[Win11 C++23 Build] Компиляция нативного рантайма .\build\fable_cli.exe ($cxx)..." -ForegroundColor Cyan
        if (-not (Test-Path ".\build")) { New-Item -ItemType Directory -Path ".\build" | Out-Null }
        $cppFiles = Get-ChildItem -Path ".\src" -Recurse -Filter "*.cpp" | ForEach-Object { $_.FullName }
        & $cxx -std=c++23 -O3 -march=native -Wall -Wextra -Wpedantic -I.\include $cppFiles -lws2_32 -o .\build\fable_cli.exe
        Write-Host "[OK] Собран .\build\fable_cli.exe! Запуск самопроверки:" -ForegroundColor Green
        .\build\fable_cli.exe --self-test
    }
    "EvolveRsi" {
        $pyExe = Find-PythonWin11
        $cxx = Find-CppCompilerWin11
        & $pyExe tools\fable_alpha_evolve_rsi.py
    }
    "TrainNative13B" {
        $pyExe = Find-PythonWin11
        Write-Host "[Win11 PyTorch Trainer] Интерпретатор: $pyExe" -ForegroundColor Cyan
        Sync-OpenCodeTempDataset
        & $pyExe train_fable_native_from_scratch.py --preset omega-loop-1.6b-eq13b
    }
    "TrainNative15B" {
        $pyExe = Find-PythonWin11
        Write-Host "[Win11 PyTorch Trainer] Интерпретатор: $pyExe" -ForegroundColor Cyan
        Sync-OpenCodeTempDataset
        & $pyExe train_fable_native_from_scratch.py --preset omega-loop-2.5b-eq15b
    }
}
