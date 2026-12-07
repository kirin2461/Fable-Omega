#include "fable/loader/safetensors.hpp"

#include <charconv>
#include <cstring>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#else
#include <fstream>
#endif

namespace fable {

namespace {

// Компактный zero-dependency парсер заголовка Safetensors (формат строго плоский:
// {"tensor_name": {"dtype": "BF16", "shape": [2048, 2048], "data_offsets": [0, 8388608]}, "__metadata__": {...}})
Result<DType> parse_safetensor_dtype(std::string_view s) {
    if (s == "F32")        return DType::FP32;
    if (s == "F16")        return DType::FP16;
    if (s == "BF16")       return DType::BF16;
    if (s == "F8_E4M3")    return DType::FP8_E4M3;
    if (s == "I8" || s == "U8") return DType::INT8;
    if (s == "MXFP4_E2M1") return DType::MXFP4_E2M1;
    if (s == "NVFP4_E2M1") return DType::NVFP4_E2M1;
    return make_error(ErrorCode::UnsupportedDType, "Unsupported safetensors dtype '{}'", s);
}

void skip_ws(std::string_view s, std::size_t& pos) noexcept {
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\n' || s[pos] == '\r' || s[pos] == '\t')) {
        ++pos;
    }
}

Result<std::string> parse_json_string(std::string_view s, std::size_t& pos) {
    skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != '"') {
        return make_error(ErrorCode::ParseError, "Expected '\"' at offset {}", pos);
    }
    ++pos;
    std::string out;
    while (pos < s.size() && s[pos] != '"') {
        if (s[pos] == '\\' && pos + 1 < s.size()) {
            ++pos;
        }
        out.push_back(s[pos++]);
    }
    if (pos >= s.size()) {
        return make_error(ErrorCode::ParseError, "Unterminated string in safetensors header");
    }
    ++pos; // закрывающая кавычка
    return out;
}

Result<std::vector<std::size_t>> parse_uint_array(std::string_view s, std::size_t& pos) {
    skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != '[') {
        return make_error(ErrorCode::ParseError, "Expected '[' at offset {}", pos);
    }
    ++pos;
    std::vector<std::size_t> nums;
    skip_ws(s, pos);
    if (pos < s.size() && s[pos] == ']') {
        ++pos;
        return nums;
    }
    while (pos < s.size()) {
        skip_ws(s, pos);
        std::size_t val = 0;
        auto [ptr, ec] = std::from_chars(s.data() + pos, s.data() + s.size(), val);
        if (ec != std::errc{}) {
            return make_error(ErrorCode::ParseError, "Invalid integer in array at offset {}", pos);
        }
        pos = static_cast<std::size_t>(ptr - s.data());
        nums.push_back(val);
        skip_ws(s, pos);
        if (pos < s.size() && s[pos] == ',') {
            ++pos;
            continue;
        }
        if (pos < s.size() && s[pos] == ']') {
            ++pos;
            break;
        }
        return make_error(ErrorCode::ParseError, "Expected ',' or ']' at offset {}", pos);
    }
    return nums;
}

Status skip_json_object(std::string_view s, std::size_t& pos) {
    skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != '{') {
        return make_error(ErrorCode::ParseError, "Expected '{{' at offset {}", pos);
    }
    int depth = 0;
    bool in_str = false;
    while (pos < s.size()) {
        char c = s[pos++];
        if (c == '"' && (pos < 2 || s[pos - 2] != '\\')) {
            in_str = !in_str;
        } else if (!in_str) {
            if (c == '{') ++depth;
            else if (c == '}') {
                if (--depth == 0) return {};
            }
        }
    }
    return make_error(ErrorCode::ParseError, "Unbalanced braces in safetensors header");
}

Result<std::unordered_map<std::string, SafeTensorMeta>> parse_header(std::string_view json) {
    std::unordered_map<std::string, SafeTensorMeta> table;
    std::size_t pos = 0;
    skip_ws(json, pos);
    if (pos >= json.size() || json[pos] != '{') {
        return make_error(ErrorCode::ParseError, "Safetensors header does not start with '{{'");
    }
    ++pos;

    while (pos < json.size()) {
        skip_ws(json, pos);
        if (pos < json.size() && json[pos] == '}') break;

        auto key_res = parse_json_string(json, pos);
        if (!key_res) return std::unexpected(key_res.error());
        skip_ws(json, pos);
        if (pos >= json.size() || json[pos] != ':') {
            return make_error(ErrorCode::ParseError, "Expected ':' after key '{}'", *key_res);
        }
        ++pos;

        if (*key_res == "__metadata__") {
            auto st = skip_json_object(json, pos);
            if (!st) return std::unexpected(st.error());
        } else {
            skip_ws(json, pos);
            if (pos >= json.size() || json[pos] != '{') {
                return make_error(ErrorCode::ParseError, "Expected tensor object for '{}'", *key_res);
            }
            ++pos;

            SafeTensorMeta meta;
            meta.name = *key_res;

            while (pos < json.size()) {
                skip_ws(json, pos);
                if (pos < json.size() && json[pos] == '}') {
                    ++pos;
                    break;
                }
                auto field = parse_json_string(json, pos);
                if (!field) return std::unexpected(field.error());
                skip_ws(json, pos);
                if (pos >= json.size() || json[pos] != ':') {
                    return make_error(ErrorCode::ParseError, "Expected ':' after field '{}'", *field);
                }
                ++pos;

                if (*field == "dtype") {
                    auto dt_str = parse_json_string(json, pos);
                    if (!dt_str) return std::unexpected(dt_str.error());
                    auto dt = parse_safetensor_dtype(*dt_str);
                    if (!dt) return std::unexpected(dt.error());
                    meta.dtype = *dt;
                } else if (*field == "shape") {
                    auto shp = parse_uint_array(json, pos);
                    if (!shp) return std::unexpected(shp.error());
                    meta.shape = std::move(*shp);
                } else if (*field == "data_offsets") {
                    auto offs = parse_uint_array(json, pos);
                    if (!offs || offs->size() != 2) {
                        return make_error(ErrorCode::ParseError, "Invalid data_offsets for '{}'", meta.name);
                    }
                    meta.data_offset_begin = (*offs)[0];
                    meta.data_offset_end = (*offs)[1];
                }

                skip_ws(json, pos);
                if (pos < json.size() && json[pos] == ',') ++pos;
            }
            table.emplace(meta.name, std::move(meta));
        }

        skip_ws(json, pos);
        if (pos < json.size() && json[pos] == ',') ++pos;
    }

    return table;
}

} // namespace

SafeTensorsFile::~SafeTensorsFile() {
    close_mapping();
}

SafeTensorsFile::SafeTensorsFile(SafeTensorsFile&& other) noexcept
    : mapped_addr_(other.mapped_addr_),
      mapped_size_(other.mapped_size_),
      payload_offset_(other.payload_offset_),
      fd_(other.fd_),
      tensors_(std::move(other.tensors_)) {
    other.mapped_addr_ = nullptr;
    other.mapped_size_ = 0;
    other.fd_ = -1;
}

SafeTensorsFile& SafeTensorsFile::operator=(SafeTensorsFile&& other) noexcept {
    if (this != &other) {
        close_mapping();
        mapped_addr_ = other.mapped_addr_;
        mapped_size_ = other.mapped_size_;
        payload_offset_ = other.payload_offset_;
        fd_ = other.fd_;
        tensors_ = std::move(other.tensors_);
        other.mapped_addr_ = nullptr;
        other.mapped_size_ = 0;
        other.fd_ = -1;
    }
    return *this;
}

void SafeTensorsFile::close_mapping() noexcept {
#if !defined(_WIN32)
    if (mapped_addr_ && mapped_size_ > 0) {
        munmap(const_cast<std::uint8_t*>(mapped_addr_), mapped_size_);
    }
    if (fd_ >= 0) {
        close(fd_);
    }
#else
    delete[] mapped_addr_;
#endif
    mapped_addr_ = nullptr;
    mapped_size_ = 0;
    fd_ = -1;
}

Result<SafeTensorsFile> SafeTensorsFile::open(const std::filesystem::path& path) {
    SafeTensorsFile st;

#if !defined(_WIN32)
    st.fd_ = ::open(path.c_str(), O_RDONLY);
    if (st.fd_ < 0) {
        return make_error(ErrorCode::IoError, "Failed to open safetensors file '{}'", path.string());
    }
    struct stat sb{};
    if (fstat(st.fd_, &sb) < 0 || sb.st_size < 8) {
        return make_error(ErrorCode::IoError, "Invalid file size for '{}'", path.string());
    }
    st.mapped_size_ = static_cast<std::size_t>(sb.st_size);
    void* addr = mmap(nullptr, st.mapped_size_, PROT_READ, MAP_PRIVATE, st.fd_, 0);
    if (addr == MAP_FAILED) {
        return make_error(ErrorCode::IoError, "mmap failed for '{}'", path.string());
    }
    // Подсказка ядру Linux читать страницы последовательно на предзагрузке весов
    madvise(addr, st.mapped_size_, MADV_SEQUENTIAL);
    st.mapped_addr_ = static_cast<const std::uint8_t*>(addr);
#else
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        return make_error(ErrorCode::IoError, "Failed to open safetensors file '{}'", path.string());
    }
    st.mapped_size_ = static_cast<std::size_t>(ifs.tellg());
    if (st.mapped_size_ < 8) {
        return make_error(ErrorCode::IoError, "Invalid safetensors size");
    }
    ifs.seekg(0);
    auto* buf = new std::uint8_t[st.mapped_size_];
    ifs.read(reinterpret_cast<char*>(buf), static_cast<std::streamsize>(st.mapped_size_));
    st.mapped_addr_ = buf;
#endif

    std::uint64_t header_len = 0;
    std::memcpy(&header_len, st.mapped_addr_, sizeof(std::uint64_t));
    if (8ULL + header_len > st.mapped_size_) {
        return make_error(ErrorCode::ParseError, "Corrupted safetensors header length ({})", header_len);
    }

    st.payload_offset_ = 8ULL + static_cast<std::size_t>(header_len);
    std::string_view json_header(reinterpret_cast<const char*>(st.mapped_addr_ + 8), static_cast<std::size_t>(header_len));

    auto parsed = parse_header(json_header);
    if (!parsed) return std::unexpected(parsed.error());
    st.tensors_ = std::move(*parsed);

    return st;
}

bool SafeTensorsFile::contains(std::string_view name) const {
    return tensors_.find(std::string(name)) != tensors_.end();
}

Result<TensorView> SafeTensorsFile::get_host_view(std::string_view name) const {
    auto it = tensors_.find(std::string(name));
    if (it == tensors_.end()) {
        return make_error(ErrorCode::InvalidArgument, "Tensor '{}' not found in safetensors", name);
    }
    const SafeTensorMeta& m = it->second;
    const std::size_t abs_begin = payload_offset_ + m.data_offset_begin;
    const std::size_t abs_end = payload_offset_ + m.data_offset_end;
    if (abs_end > mapped_size_) {
        return make_error(ErrorCode::ParseError, "Tensor '{}' offset out of file bounds", name);
    }

    auto* raw_ptr = const_cast<std::uint8_t*>(mapped_addr_ + abs_begin);
    return TensorView(raw_ptr, m.shape, m.dtype, DeviceType::CPU);
}

std::vector<std::string> SafeTensorsFile::tensor_names() const {
    std::vector<std::string> names;
    names.reserve(tensors_.size());
    for (const auto& [k, _] : tensors_) {
        names.push_back(k);
    }
    return names;
}

} // namespace fable
