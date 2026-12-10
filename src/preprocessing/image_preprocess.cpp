#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <string>

#include "preprocessing/image.hpp"

namespace edgeai {
namespace {

// Reads the next whitespace-separated header token, skipping '#' comments.
bool nextToken(std::istream& is, std::string& tok) {
    tok.clear();
    int c;
    while ((c = is.get()) != EOF) {
        if (c == '#') {
            while ((c = is.get()) != EOF && c != '\n') {}
            continue;
        }
        if (!std::isspace(c)) break;
    }
    if (c == EOF) return false;
    do {
        tok.push_back(static_cast<char>(c));
    } while ((c = is.get()) != EOF && !std::isspace(c));
    return true;  // the single whitespace after the token has been consumed
}

}  // namespace

Status readPPM(const std::string& path, Image& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return Status::Error("cannot open " + path);
    std::string magic, w, h, maxval;
    if (!nextToken(f, magic) || !nextToken(f, w) || !nextToken(f, h) || !nextToken(f, maxval))
        return Status::Error("truncated PPM header: " + path);
    if (magic != "P6") return Status::Error("only binary P6 PPM is supported: " + path);
    int width = 0, height = 0, mv = 0;
    try {
        width = std::stoi(w);
        height = std::stoi(h);
        mv = std::stoi(maxval);
    } catch (...) {
        return Status::Error("malformed PPM header: " + path);
    }
    if (width <= 0 || height <= 0 || width > 32768 || height > 32768)
        return Status::Error("invalid PPM dimensions: " + path);
    if (mv != 255) return Status::Error("only maxval 255 is supported: " + path);

    Image img;
    img.width = width;
    img.height = height;
    img.channels = 3;
    img.data.resize(static_cast<std::size_t>(width) * height * 3);
    f.read(reinterpret_cast<char*>(img.data.data()), static_cast<std::streamsize>(img.data.size()));
    if (f.gcount() != static_cast<std::streamsize>(img.data.size()))
        return Status::Error("truncated PPM pixel data: " + path);
    out = std::move(img);
    return Status::Ok();
}

Status writePPM(const std::string& path, const Image& img) {
    if (img.channels != 3) return Status::Error("writePPM requires 3 channels");
    std::ofstream f(path, std::ios::binary);
    if (!f) return Status::Error("cannot open " + path);
    f << "P6\n" << img.width << ' ' << img.height << "\n255\n";
    f.write(reinterpret_cast<const char*>(img.data.data()), static_cast<std::streamsize>(img.data.size()));
    return f ? Status::Ok() : Status::Error("write failed: " + path);
}

std::vector<float> resizeBilinear(const Image& src, int out_w, int out_h) {
    const int in_w = src.width, in_h = src.height, c = src.channels;
    std::vector<float> out(static_cast<std::size_t>(out_w) * out_h * c);
    const float sx = static_cast<float>(in_w) / static_cast<float>(out_w);
    const float sy = static_cast<float>(in_h) / static_cast<float>(out_h);

    // Precompute horizontal taps.
    std::vector<int> x0(out_w), x1(out_w);
    std::vector<float> wx(out_w);
    for (int x = 0; x < out_w; ++x) {
        float fx = (static_cast<float>(x) + 0.5f) * sx - 0.5f;
        fx = std::min(std::max(fx, 0.0f), static_cast<float>(in_w - 1));
        x0[x] = static_cast<int>(std::floor(fx));
        x1[x] = std::min(x0[x] + 1, in_w - 1);
        wx[x] = fx - static_cast<float>(x0[x]);
    }

    for (int y = 0; y < out_h; ++y) {
        float fy = (static_cast<float>(y) + 0.5f) * sy - 0.5f;
        fy = std::min(std::max(fy, 0.0f), static_cast<float>(in_h - 1));
        const int y0 = static_cast<int>(std::floor(fy));
        const int y1 = std::min(y0 + 1, in_h - 1);
        const float wy = fy - static_cast<float>(y0);
        const uint8_t* r0 = &src.data[static_cast<std::size_t>(y0) * in_w * c];
        const uint8_t* r1 = &src.data[static_cast<std::size_t>(y1) * in_w * c];
        float* dst = &out[static_cast<std::size_t>(y) * out_w * c];
        for (int x = 0; x < out_w; ++x) {
            for (int ch = 0; ch < c; ++ch) {
                const float a = r0[x0[x] * c + ch], b = r0[x1[x] * c + ch];
                const float d = r1[x0[x] * c + ch], e = r1[x1[x] * c + ch];
                const float top = a * (1.0f - wx[x]) + b * wx[x];
                const float bot = d * (1.0f - wx[x]) + e * wx[x];
                dst[x * c + ch] = top * (1.0f - wy) + bot * wy;
            }
        }
    }
    return out;
}

Status preprocessToNCHW(const Image& src, const PreprocessConfig& cfg, std::vector<float>& out) {
    if (src.channels != 3) return Status::Error("preprocessToNCHW expects a 3-channel image");
    if (src.data.size() != static_cast<std::size_t>(src.width) * src.height * 3)
        return Status::Error("image buffer size does not match dimensions");
    if (cfg.target_width <= 0 || cfg.target_height <= 0) return Status::Error("invalid target size");
    for (float s : cfg.std)
        if (s == 0.0f) return Status::Error("std must be non-zero");

    const int W = cfg.target_width, H = cfg.target_height;
    std::vector<float> hwc;
    if (src.width == W && src.height == H) {
        hwc.assign(src.data.begin(), src.data.end());
    } else {
        hwc = resizeBilinear(src, W, H);
    }

    const bool swap = cfg.input_order != cfg.model_order;
    const std::size_t plane = static_cast<std::size_t>(W) * H;
    out.resize(plane * 3);
    for (int c = 0; c < 3; ++c) {
        const int src_c = swap ? 2 - c : c;
        const float m = cfg.mean[c], inv_s = 1.0f / cfg.std[c];
        float* dst = &out[c * plane];
        for (std::size_t i = 0; i < plane; ++i) dst[i] = (hwc[i * 3 + src_c] * cfg.scale - m) * inv_s;
    }
    return Status::Ok();
}

std::vector<float> hwcToChw(const std::vector<float>& hwc, int h, int w, int c) {
    std::vector<float> chw(hwc.size());
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            for (int k = 0; k < c; ++k)
                chw[(static_cast<std::size_t>(k) * h + y) * w + x] = hwc[(static_cast<std::size_t>(y) * w + x) * c + k];
    return chw;
}

std::vector<float> chwToHwc(const std::vector<float>& chw, int h, int w, int c) {
    std::vector<float> hwc(chw.size());
    for (int k = 0; k < c; ++k)
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                hwc[(static_cast<std::size_t>(y) * w + x) * c + k] = chw[(static_cast<std::size_t>(k) * h + y) * w + x];
    return hwc;
}

}  // namespace edgeai
