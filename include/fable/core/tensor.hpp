#pragma once

#include "fable/core/dtype.hpp"
#include "fable/core/memory.hpp"
#include "fable/core/status.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <span>

#if __has_include(<mdspan>)
#include <mdspan>
#define FABLE_HAS_STD_MDSPAN 1
#else
#define FABLE_HAS_STD_MDSPAN 0
#endif

namespace fable {

inline constexpr std::size_t kMaxTensorDims = 4;

#if FABLE_HAS_STD_MDSPAN
template <typename T>
using Matrix2DView = std::mdspan<T, std::dextents<std::size_t, 2>>;
#else
// Переносимая zero-overhead 2D-вьюха с нативным многомерным оператором C++23 operator[r, c]
// (на случай сборки через GCC 14 libstdc++, где заголовок <mdspan> ещё не поставляется)
template <typename T>
class Matrix2DView {
public:
    constexpr Matrix2DView(T* ptr, std::size_t rows, std::size_t cols) noexcept
        : ptr_(ptr), rows_(rows), cols_(cols) {}

    [[nodiscard]] constexpr T& operator[](std::size_t r, std::size_t c) const noexcept {
        return ptr_[r * cols_ + c];
    }

    [[nodiscard]] constexpr std::size_t extent(std::size_t dim) const noexcept {
        return dim == 0 ? rows_ : cols_;
    }

private:
    T* ptr_ = nullptr;
    std::size_t rows_ = 0;
    std::size_t cols_ = 0;
};
#endif

// Неблокирующая легковесная вьюха (не владеет памятью — идеальна для передачи в ядра и zero-copy из Safetensors)
class TensorView {
public:
    TensorView() = default;

    TensorView(void* data, std::span<const std::size_t> shape, DType dtype, DeviceType device) noexcept
        : data_(data), rank_(shape.size()), dtype_(dtype), device_(device) {
        std::size_t stride = 1;
        for (std::size_t i = 0; i < rank_; ++i) {
            shape_[i] = shape[i];
        }
        for (std::size_t i = rank_; i > 0; --i) {
            strides_[i - 1] = stride;
            stride *= shape_[i - 1];
        }
    }

    [[nodiscard]] void* data() noexcept { return data_; }
    [[nodiscard]] const void* data() const noexcept { return data_; }

    template <typename T>
    [[nodiscard]] T* typed_data() noexcept { return static_cast<T*>(data_); }

    template <typename T>
    [[nodiscard]] const T* typed_data() const noexcept { return static_cast<const T*>(data_); }

    // Многомерный C++23 доступ [row, col] без оверхеда (std::mdspan или встроенный Matrix2DView)
    template <typename T>
    [[nodiscard]] Matrix2DView<T> as_matrix_2d() noexcept {
        return Matrix2DView<T>(typed_data<T>(), shape_[0], shape_[1]);
    }

    template <typename T>
    [[nodiscard]] Matrix2DView<const T> as_matrix_2d() const noexcept {
        return Matrix2DView<const T>(typed_data<T>(), shape_[0], shape_[1]);
    }

    [[nodiscard]] std::span<const std::size_t> shape() const noexcept {
        return {shape_.data(), rank_};
    }

    [[nodiscard]] std::size_t numel() const noexcept {
        if (rank_ == 0) return 0;
        std::size_t count = 1;
        for (std::size_t i = 0; i < rank_; ++i) count *= shape_[i];
        return count;
    }

    [[nodiscard]] std::size_t nbytes() const noexcept {
        return compute_nbytes(numel(), dtype_);
    }

    [[nodiscard]] DType dtype() const noexcept { return dtype_; }
    [[nodiscard]] DeviceType device() const noexcept { return device_; }
    [[nodiscard]] std::size_t rank() const noexcept { return rank_; }

private:
    void* data_ = nullptr;
    std::array<std::size_t, kMaxTensorDims> shape_{0, 0, 0, 0};
    std::array<std::size_t, kMaxTensorDims> strides_{0, 0, 0, 0};
    std::size_t rank_ = 0;
    DType dtype_ = DType::FP32;
    DeviceType device_ = DeviceType::CPU;
};

// Владеющий тензор (держит MemoryBuffer внутри)
class Tensor {
public:
    Tensor() = default;

    [[nodiscard]] static Result<Tensor> zeros(std::span<const std::size_t> shape, DType dtype, DeviceType device) {
        if (shape.empty() || shape.size() > kMaxTensorDims) {
            return make_error(ErrorCode::InvalidArgument, "Tensor rank must be between 1 and {}", kMaxTensorDims);
        }
        std::size_t count = 1;
        for (std::size_t d : shape) count *= d;
        const std::size_t bytes = compute_nbytes(count, dtype);

        auto buf_res = MemoryBuffer::allocate(bytes, device);
        if (!buf_res) return std::unexpected(buf_res.error());

        return Tensor(std::move(*buf_res), shape, dtype);
    }

    [[nodiscard]] TensorView view() noexcept {
        return TensorView(buffer_.data(), std::span<const std::size_t>(shape_.data(), rank_), dtype_, buffer_.device());
    }

    [[nodiscard]] TensorView view() const noexcept {
        return TensorView(const_cast<void*>(buffer_.data()), std::span<const std::size_t>(shape_.data(), rank_), dtype_, buffer_.device());
    }

    [[nodiscard]] MemoryBuffer& buffer() noexcept { return buffer_; }
    [[nodiscard]] const MemoryBuffer& buffer() const noexcept { return buffer_; }

private:
    Tensor(MemoryBuffer&& buf, std::span<const std::size_t> shape, DType dtype) noexcept
        : buffer_(std::move(buf)), rank_(shape.size()), dtype_(dtype) {
        for (std::size_t i = 0; i < rank_; ++i) shape_[i] = shape[i];
    }

    MemoryBuffer buffer_;
    std::array<std::size_t, kMaxTensorDims> shape_{0, 0, 0, 0};
    std::size_t rank_ = 0;
    DType dtype_ = DType::FP32;
};

} // namespace fable
