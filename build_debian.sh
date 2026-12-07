#!/usr/bin/env bash
set -Eeuo pipefail

# Debian build helper for fable-infer.
# Usage:
#   ./build_debian.sh --cpu
#   ./build_debian.sh --cuda
#   ./build_debian.sh --cuda --arch 120

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${ROOT_DIR}/build"
MODE="cpu"
ARCH=""
JOBS="$(nproc 2>/dev/null || printf '2')"

while (($#)); do
    case "$1" in
        --cpu) MODE="cpu" ;;
        --cuda) MODE="cuda" ;;
        --arch)
            [[ $# -ge 2 ]] || { echo "--arch requires a value" >&2; exit 2; }
            ARCH="$2"
            shift
            ;;
        --jobs|-j)
            [[ $# -ge 2 ]] || { echo "--jobs requires a value" >&2; exit 2; }
            JOBS="$2"
            shift
            ;;
        --clean) rm -rf -- "${BUILD_DIR}" ;;
        --help|-h)
            sed -n '1,12p' "$0"
            exit 0
            ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done

command -v cmake >/dev/null || { echo "cmake is required" >&2; exit 1; }
command -v c++ >/dev/null || { echo "a C++ compiler is required" >&2; exit 1; }

if command -v ninja >/dev/null; then
    GENERATOR="Ninja"
else
    GENERATOR="Unix Makefiles"
fi

cmake_args=(
    -S "${ROOT_DIR}"
    -B "${BUILD_DIR}"
    -G "${GENERATOR}"
    -DCMAKE_BUILD_TYPE=Release
    -DFABLE_USE_CUDA=OFF
)

if [[ "$MODE" == "cuda" ]]; then
    command -v nvcc >/dev/null || {
        echo "CUDA mode requested, but nvcc was not found in PATH" >&2
        exit 1
    }
    cmake_args+=("-DFABLE_USE_CUDA=ON")
    if [[ -n "$ARCH" ]]; then
        cmake_args+=("-DFABLE_CUDA_ARCHITECTURES=${ARCH}")
    fi
fi

cmake "${cmake_args[@]}"
cmake --build "${BUILD_DIR}" --parallel "${JOBS}"

"${BUILD_DIR}/fable_cli" --help
"${BUILD_DIR}/fable_cli" --verify-25
