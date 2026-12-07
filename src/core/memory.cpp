#include "fable/core/memory.hpp"

#include <cstdlib>
#include <cstring>

#if defined(FABLE_ENABLE_CUDA)
#include <cuda_runtime.h>
#endif

namespace fable {

MemoryBuffer::~MemoryBuffer() {
    release();
}

MemoryBuffer::MemoryBuffer(MemoryBuffer&& other) noexcept
    : ptr_(other.ptr_), bytes_(other.bytes_), device_(other.device_) {
    other.ptr_ = nullptr;
    other.bytes_ = 0;
}

MemoryBuffer& MemoryBuffer::operator=(MemoryBuffer&& other) noexcept {
    if (this != &other) {
        release();
        ptr_ = other.ptr_;
        bytes_ = other.bytes_;
        device_ = other.device_;
        other.ptr_ = nullptr;
        other.bytes_ = 0;
    }
    return *this;
}

void MemoryBuffer::release() noexcept {
    if (!ptr_) return;

#if defined(FABLE_ENABLE_CUDA)
    if (device_ == DeviceType::CUDA) {
        cudaFree(ptr_);
        ptr_ = nullptr;
        bytes_ = 0;
        return;
    }
    if (device_ == DeviceType::PinnedHost) {
        cudaFreeHost(ptr_);
        ptr_ = nullptr;
        bytes_ = 0;
        return;
    }
#endif
    std::free(ptr_);
    ptr_ = nullptr;
    bytes_ = 0;
}

Result<MemoryBuffer> MemoryBuffer::allocate(std::size_t bytes, DeviceType device) {
    if (bytes == 0) {
        return make_error(ErrorCode::InvalidArgument, "Cannot allocate 0 bytes");
    }

    if (device == DeviceType::CUDA || device == DeviceType::PinnedHost) {
#if defined(FABLE_ENABLE_CUDA)
        void* p = nullptr;
        cudaError_t err = cudaSuccess;
        if (device == DeviceType::CUDA) {
            err = cudaMalloc(&p, bytes);
            if (err == cudaSuccess) {
                cudaMemset(p, 0, bytes);
            }
        } else {
            // Page-locked DDR5 память: даёт максимальную скорость PCIe DMA при подкачке MoE-экспертов в RTX 5050!
            err = cudaHostAlloc(&p, bytes, cudaHostAllocMapped);
            if (err == cudaSuccess) {
                std::memset(p, 0, bytes);
            }
        }
        if (err != cudaSuccess) {
            return make_error(
                ErrorCode::OutOfMemory,
                "CUDA allocation of {} bytes failed: {}",
                bytes,
                cudaGetErrorString(err)
            );
        }
        return MemoryBuffer(p, bytes, device);
#else
        return make_error(ErrorCode::CudaError, "Engine built without FABLE_ENABLE_CUDA");
#endif
    }

    // Выравнивание 64 байта под кэш-линии CPU и AVX2/AVX-512
    const std::size_t aligned_bytes = (bytes + 63ULL) & ~63ULL;
#if defined(_MSC_VER)
    void* p = _aligned_malloc(aligned_bytes, 64);
#else
    void* p = std::aligned_alloc(64, aligned_bytes);
#endif
    if (!p) {
        return make_error(ErrorCode::OutOfMemory, "Host aligned_alloc of {} bytes failed", aligned_bytes);
    }
    std::memset(p, 0, aligned_bytes);
    return MemoryBuffer(p, bytes, DeviceType::CPU);
}

Status MemoryBuffer::copy_from_host(const void* src, std::size_t bytes) {
    if (bytes > bytes_) {
        return make_error(ErrorCode::InvalidArgument, "copy_from_host overflow ({} > {})", bytes, bytes_);
    }
#if defined(FABLE_ENABLE_CUDA)
    if (device_ == DeviceType::CUDA) {
        cudaError_t err = cudaMemcpy(ptr_, src, bytes, cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            return make_error(ErrorCode::CudaError, "cudaMemcpy H2D failed: {}", cudaGetErrorString(err));
        }
        return {};
    }
#endif
    std::memcpy(ptr_, src, bytes);
    return {};
}

Status MemoryBuffer::copy_to_host(void* dst, std::size_t bytes) const {
    if (bytes > bytes_) {
        return make_error(ErrorCode::InvalidArgument, "copy_to_host overflow ({} > {})", bytes, bytes_);
    }
#if defined(FABLE_ENABLE_CUDA)
    if (device_ == DeviceType::CUDA) {
        cudaError_t err = cudaMemcpy(dst, ptr_, bytes, cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) {
            return make_error(ErrorCode::CudaError, "cudaMemcpy D2H failed: {}", cudaGetErrorString(err));
        }
        return {};
    }
#endif
    std::memcpy(dst, ptr_, bytes);
    return {};
}

Result<VramStats> query_device_stats() {
#if defined(FABLE_ENABLE_CUDA)
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) {
        return make_error(ErrorCode::CudaError, "No CUDA device available: {}", cudaGetErrorString(err));
    }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, dev);

    std::size_t free_b = 0;
    std::size_t total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);

    return VramStats{
        .free_bytes = free_b,
        .total_bytes = total_b,
        .device_name = prop.name,
        .compute_major = prop.major,
        .compute_minor = prop.minor,
    };
#else
    return VramStats{
        .free_bytes = 0,
        .total_bytes = 0,
        .device_name = "CPU Fallback Mode (Build with -DFABLE_USE_CUDA=ON on RTX 5050)",
        .compute_major = 0,
        .compute_minor = 0,
    };
#endif
}

bool is_cuda_compiled() noexcept {
#if defined(FABLE_ENABLE_CUDA)
    return true;
#else
    return false;
#endif
}

} // namespace fable
