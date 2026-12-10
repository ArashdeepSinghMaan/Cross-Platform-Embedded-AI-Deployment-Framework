#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace edgeai {

enum class DataType { kFloat32, kFloat16, kInt8, kUInt8, kInt32, kInt64, kBool, kUnknown };

enum class Precision { kFP32, kFP16, kINT8 };

const char* toString(DataType t);
const char* toString(Precision p);
bool parsePrecision(const std::string& s, Precision& out);

/// Size in bytes of one element; 0 for kUnknown.
std::size_t elementSize(DataType t);

struct TensorInfo {
    std::string name;
    std::vector<int64_t> shape;  ///< -1 marks a dynamic dimension
    DataType data_type = DataType::kUnknown;

    /// Number of elements, or -1 if any dimension is dynamic.
    int64_t elementCount() const;
    std::string shapeString() const;
};

/// Lightweight error type. Backends never throw across the interface.
class Status {
public:
    static Status Ok() { return Status(); }
    static Status Error(std::string message) { return Status(std::move(message)); }

    bool ok() const { return ok_; }
    explicit operator bool() const { return ok_; }
    const std::string& message() const { return message_; }

private:
    Status() = default;
    explicit Status(std::string m) : ok_(false), message_(std::move(m)) {}
    bool ok_ = true;
    std::string message_;
};

}  // namespace edgeai
