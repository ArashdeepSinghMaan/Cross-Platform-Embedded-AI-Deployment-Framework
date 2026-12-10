#include <cstdio>
#include <fstream>
#include <string>

#include "preprocessing/image.hpp"
#include "test_framework.hpp"

using namespace edgeai;

static Image makeGradient(int w, int h) {
    Image img{w, h, 3, std::vector<uint8_t>(static_cast<std::size_t>(w) * h * 3)};
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            for (int c = 0; c < 3; ++c)
                img.data[(static_cast<std::size_t>(y) * w + x) * 3 + c] = static_cast<uint8_t>((x * 7 + y * 13 + c * 50) % 256);
    return img;
}

TEST(resize_same_size_is_identity) {
    Image img = makeGradient(9, 5);
    auto out = resizeBilinear(img, 9, 5);
    for (std::size_t i = 0; i < out.size(); ++i) CHECK_NEAR(out[i], img.data[i], 1e-5);
}

TEST(resize_constant_image_stays_constant) {
    Image img{17, 11, 3, std::vector<uint8_t>(17 * 11 * 3, 42)};
    for (float v : resizeBilinear(img, 5, 23)) CHECK_NEAR(v, 42.0, 1e-4);
}

TEST(normalisation_values) {
    Image img{1, 1, 3, {255, 0, 128}};
    PreprocessConfig cfg;
    cfg.target_width = cfg.target_height = 1;
    std::vector<float> t;
    CHECK(preprocessToNCHW(img, cfg, t).ok());
    CHECK(t.size() == 3);
    CHECK_NEAR(t[0], (1.0f - 0.485f) / 0.229f, 1e-5);
    CHECK_NEAR(t[1], (0.0f - 0.456f) / 0.224f, 1e-5);
    CHECK_NEAR(t[2], (128.0f / 255.0f - 0.406f) / 0.225f, 1e-5);
}

TEST(bgr_to_rgb_swap) {
    Image img{1, 1, 3, {10, 20, 30}};  // stored as BGR
    PreprocessConfig cfg;
    cfg.target_width = cfg.target_height = 1;
    cfg.input_order = ColorOrder::kBGR;
    cfg.scale = 1.0f;
    cfg.mean = {0, 0, 0};
    cfg.std = {1, 1, 1};
    std::vector<float> t;
    CHECK(preprocessToNCHW(img, cfg, t).ok());
    CHECK_NEAR(t[0], 30, 0);  // R
    CHECK_NEAR(t[1], 20, 0);
    CHECK_NEAR(t[2], 10, 0);  // B
}

TEST(layout_roundtrip) {
    std::vector<float> hwc(4 * 3 * 2);
    for (std::size_t i = 0; i < hwc.size(); ++i) hwc[i] = static_cast<float>(i);
    auto chw = hwcToChw(hwc, 4, 3, 2);
    CHECK(chw[1] == hwc[2]);  // (c=0, y=0, x=1) == hwc[(0*3+1)*2+0]
    CHECK(chwToHwc(chw, 4, 3, 2) == hwc);
}

TEST(rejects_invalid_input) {
    Image bad{4, 4, 1, std::vector<uint8_t>(16)};
    std::vector<float> t;
    CHECK(!preprocessToNCHW(bad, PreprocessConfig{}, t).ok());
    Image wrong_size{4, 4, 3, std::vector<uint8_t>(10)};
    CHECK(!preprocessToNCHW(wrong_size, PreprocessConfig{}, t).ok());
    PreprocessConfig zero_std;
    zero_std.std = {1, 0, 1};
    CHECK(!preprocessToNCHW(makeGradient(4, 4), zero_std, t).ok());
}

TEST(ppm_roundtrip_and_errors) {
    Image img = makeGradient(6, 4);
    const std::string path = "edgeai_test_roundtrip.ppm";
    CHECK(writePPM(path, img).ok());
    Image back;
    CHECK(readPPM(path, back).ok());
    CHECK(back.width == 6 && back.height == 4 && back.data == img.data);
    std::remove(path.c_str());

    Image tmp;
    CHECK(!readPPM("does/not/exist.ppm", tmp).ok());
    const std::string trunc = "edgeai_test_trunc.ppm";
    std::ofstream(trunc, std::ios::binary) << "P6\n# comment\n10 10\n255\nabc";
    CHECK(!readPPM(trunc, tmp).ok());
    std::remove(trunc.c_str());
}

// Parity with the Python reference preprocessing (scripts/common/preprocess.py).
// Fixture produced by tests/test_data/generate_fixtures.py.
TEST(parity_with_python_reference) {
    const std::string dir = EDGEAI_TEST_DATA_DIR;
    Image img;
    Status s = readPPM(dir + "/parity_input.ppm", img);
    CHECK(s.ok());
    if (!s.ok()) return;
    PreprocessConfig cfg;
    cfg.target_width = 20;
    cfg.target_height = 16;
    std::vector<float> got;
    CHECK(preprocessToNCHW(img, cfg, got).ok());

    std::ifstream f(dir + "/parity_expected_nchw.f32", std::ios::binary);
    std::vector<float> expected(got.size());
    f.read(reinterpret_cast<char*>(expected.data()), static_cast<std::streamsize>(expected.size() * sizeof(float)));
    CHECK(f.gcount() == static_cast<std::streamsize>(expected.size() * sizeof(float)));
    double max_err = 0;
    for (std::size_t i = 0; i < got.size(); ++i) max_err = std::max(max_err, static_cast<double>(std::fabs(got[i] - expected[i])));
    std::printf("  parity max abs error: %.3g\n", max_err);
    CHECK(max_err < 1e-4);
}

EDGEAI_TEST_MAIN()
