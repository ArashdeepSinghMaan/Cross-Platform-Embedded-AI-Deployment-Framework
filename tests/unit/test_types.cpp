#include "inference/types.hpp"
#include "test_framework.hpp"

using namespace edgeai;

TEST(element_count_static) {
    TensorInfo t{"x", {1, 3, 224, 224}, DataType::kFloat32};
    CHECK(t.elementCount() == 1 * 3 * 224 * 224);
    CHECK(t.shapeString() == "[1x3x224x224]");
}

TEST(element_count_dynamic_and_empty) {
    TensorInfo d{"x", {-1, 3, 8, 8}, DataType::kFloat32};
    CHECK(d.elementCount() == -1);
    TensorInfo e{"x", {}, DataType::kFloat32};
    CHECK(e.elementCount() == 0);
}

TEST(element_sizes) {
    CHECK(elementSize(DataType::kFloat32) == 4);
    CHECK(elementSize(DataType::kFloat16) == 2);
    CHECK(elementSize(DataType::kInt8) == 1);
    CHECK(elementSize(DataType::kInt64) == 8);
    CHECK(elementSize(DataType::kUnknown) == 0);
}

TEST(precision_parse) {
    Precision p{};
    CHECK(parsePrecision("FP16", p) && p == Precision::kFP16);
    CHECK(parsePrecision("int8", p) && p == Precision::kINT8);
    CHECK(!parsePrecision("bf16", p));
    CHECK(std::string(toString(Precision::kFP32)) == "fp32");
}

TEST(status_semantics) {
    Status ok = Status::Ok();
    CHECK(ok.ok() && static_cast<bool>(ok) && ok.message().empty());
    Status err = Status::Error("boom");
    CHECK(!err.ok() && !err && err.message() == "boom");
}

EDGEAI_TEST_MAIN()
