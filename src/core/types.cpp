#include "inference/types.hpp"

#include <algorithm>
#include <cctype>
#include <sstream>

namespace edgeai {

const char* toString(DataType t) {
    switch (t) {
        case DataType::kFloat32: return "float32";
        case DataType::kFloat16: return "float16";
        case DataType::kInt8: return "int8";
        case DataType::kUInt8: return "uint8";
        case DataType::kInt32: return "int32";
        case DataType::kInt64: return "int64";
        case DataType::kBool: return "bool";
        default: return "unknown";
    }
}

const char* toString(Precision p) {
    switch (p) {
        case Precision::kFP32: return "fp32";
        case Precision::kFP16: return "fp16";
        case Precision::kINT8: return "int8";
    }
    return "unknown";
}

bool parsePrecision(const std::string& s, Precision& out) {
    std::string l(s);
    std::transform(l.begin(), l.end(), l.begin(), [](unsigned char c) { return std::tolower(c); });
    if (l == "fp32") { out = Precision::kFP32; return true; }
    if (l == "fp16") { out = Precision::kFP16; return true; }
    if (l == "int8") { out = Precision::kINT8; return true; }
    return false;
}

std::size_t elementSize(DataType t) {
    switch (t) {
        case DataType::kFloat32: case DataType::kInt32: return 4;
        case DataType::kFloat16: return 2;
        case DataType::kInt8: case DataType::kUInt8: case DataType::kBool: return 1;
        case DataType::kInt64: return 8;
        default: return 0;
    }
}

int64_t TensorInfo::elementCount() const {
    if (shape.empty()) return 0;
    int64_t n = 1;
    for (int64_t d : shape) {
        if (d < 0) return -1;
        n *= d;
    }
    return n;
}

std::string TensorInfo::shapeString() const {
    std::ostringstream os;
    os << '[';
    for (std::size_t i = 0; i < shape.size(); ++i) os << (i ? "x" : "") << shape[i];
    os << ']';
    return os.str();
}

}  // namespace edgeai
