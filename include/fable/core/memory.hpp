#pragma once

#include "fable/core/status.hpp"
#include <cstddef>
#include <cstdint>

namespace fable {

enum class DeviceType : std::uint8_t {
    CPU = 0,
    CUDA = 1,
    PinnedHost = 2, // Page-locked DDR5 RAM для быстрой асинхронной подкачки MoE-экспертов в 8 ГБ VRAM
};

struct VramStats {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    std::string device_name;
    int compute_major = 0;
    int compute_minor = 0;
};

// RAII-буфер памяти (владеет выделенным участком VRAM, Pinned RAM или обычной RAM)
class MemoryBuffer {
public:
    MemoryBuffer() = default;
    ~MemoryBuffer();

    MemoryBuffer(const MemoryBuffer&) = delete;
    MemoryBuffer& operator=(const MemoryBuffer&) = delete;

    MemoryBuffer(MemoryBuffer&& other) noexcept;
    MemoryBuffer& operator=(MemoryBuffer&& other) noexcept;

    [[nodiscard]] static Result<MemoryBuffer> allocate(std::size_t bytes, DeviceType device);

    // Копирование Host <-> Device
    [[nodiscard]] Status copy_from_host(const void* src, std::size_t bytes);
    [[nodiscard]] Status copy_to_host(void* dst, std::size_t bytes) const;

    [[nodiscard]] void* data() noexcept { return ptr_; }
    [[nodiscard]] const void* data() const noexcept { return ptr_; }
    [[nodiscard]] std::size_t size_bytes() const noexcept { return bytes_; }
    [[nodiscard]] DeviceType device() const noexcept { return device_; }

private:
    MemoryBuffer(void* ptr, std::size_t bytes, DeviceType device) noexcept
        : ptr_(ptr), bytes_(bytes), device_(device) {}

    void release() noexcept;

    void* ptr_ = nullptr;
    std::size_t bytes_ = 0;
    DeviceType device_ = DeviceType::CPU;
};

[[nodiscard]] Result<VramStats> query_device_stats();
[[nodiscard]] bool is_cuda_compiled() noexcept;

} // namespace fable
