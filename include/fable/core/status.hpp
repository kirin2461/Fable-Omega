#pragma once

#include <expected>
#include <format>
#include <string>
#include <string_view>
#include <utility>

namespace fable {

enum class ErrorCode {
    InvalidArgument,
    IoError,
    ParseError,
    OutOfMemory,
    CudaError,
    ShapeMismatch,
    UnsupportedDType,
};

struct Error {
    ErrorCode code;
    std::string message;

    [[nodiscard]] std::string to_string() const {
        std::string_view prefix = "UnknownError";
        switch (code) {
            case ErrorCode::InvalidArgument:  prefix = "InvalidArgument"; break;
            case ErrorCode::IoError:          prefix = "IoError"; break;
            case ErrorCode::ParseError:       prefix = "ParseError"; break;
            case ErrorCode::OutOfMemory:      prefix = "OutOfMemory"; break;
            case ErrorCode::CudaError:        prefix = "CudaError"; break;
            case ErrorCode::ShapeMismatch:    prefix = "ShapeMismatch"; break;
            case ErrorCode::UnsupportedDType: prefix = "UnsupportedDType"; break;
        }
        return std::format("[{}] {}", prefix, message);
    }
};

// Идиоматичный C++23 тип возврата вместо исключений (zero-overhead на горячем пути инференса)
template <typename T>
using Result = std::expected<T, Error>;

using Status = std::expected<void, Error>;

template <typename... Args>
[[nodiscard]] std::unexpected<Error> make_error(ErrorCode code, std::format_string<Args...> fmt, Args&&... args) {
    return std::unexpected<Error>{Error{code, std::format(fmt, std::forward<Args>(args)...)}};
}

} // namespace fable
