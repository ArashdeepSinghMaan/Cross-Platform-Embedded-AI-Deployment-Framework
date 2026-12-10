#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "inference/types.hpp"

namespace edgeai {

/// Interleaved 8-bit image (HWC).
struct Image {
    int width = 0;
    int height = 0;
    int channels = 0;
    std::vector<uint8_t> data;

    bool empty() const { return data.empty(); }
};

/// Read a binary PPM (P6, maxval 255). Kept dependency-free on purpose; convert
/// other formats with e.g. `python -c "from PIL import Image; Image.open('a.jpg').save('a.ppm')"`.
Status readPPM(const std::string& path, Image& out);
Status writePPM(const std::string& path, const Image& img);

enum class ColorOrder { kRGB, kBGR };

struct PreprocessConfig {
    int target_width = 224;
    int target_height = 224;
    ColorOrder input_order = ColorOrder::kRGB;  ///< order of the source pixels
    ColorOrder model_order = ColorOrder::kRGB;  ///< order the model expects
    float scale = 1.0f / 255.0f;
    std::array<float, 3> mean = {0.485f, 0.456f, 0.406f};
    std::array<float, 3> std = {0.229f, 0.224f, 0.225f};
};

/// Bilinear resize, half-pixel centres (align_corners = false), float HWC output
/// in the source value range. Matches scripts/common/preprocess.py::resize_bilinear.
std::vector<float> resizeBilinear(const Image& src, int out_w, int out_h);

/// Image -> NCHW float32 tensor (batch 1): resize, channel reorder, scale, normalise.
Status preprocessToNCHW(const Image& src, const PreprocessConfig& cfg, std::vector<float>& out);

/// NHWC <-> NCHW for a single image.
std::vector<float> hwcToChw(const std::vector<float>& hwc, int h, int w, int c);
std::vector<float> chwToHwc(const std::vector<float>& chw, int h, int w, int c);

}  // namespace edgeai
