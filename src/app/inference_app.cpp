// inference_app — run one model through any compiled-in backend.
//
//   inference_app --list-backends
//   inference_app --backend tensorrt --model models/onnx/model.onnx --precision fp16 \
//                 --cache models/artifacts/model_fp16.engine --input examples/image_inference/sample.ppm
//   inference_app ... --benchmark 1000 --warmup 50 --result-json benchmarks/results/trt_fp16.json
//   inference_app ... --input-tensor x.f32 --dump-output y.f32        (numerical tests)

#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "benchmarking/latency_stats.hpp"
#include "inference/backend_factory.hpp"
#include "postprocessing/classification.hpp"
#include "preprocessing/image.hpp"

using namespace edgeai;

namespace {

struct Args {
    std::string backend, model, input_image, input_tensor, dump_output, result_json, platform_name = "unknown";
    std::string precision = "fp32", cache, calib_dir, calib_cache;
    int dla_core = -1, device = 0, topk = 5, iterations = 0, warmup = 20;
    std::size_t workspace_mb = 1024;
    PreprocessConfig pre;
    bool list = false, verbose = false, bgr_model = false;
};

void usage() {
    std::cout <<
        "Usage: inference_app --backend NAME --model PATH (--input IMG.ppm | --input-tensor X.f32) [options]\n"
        "  --list-backends            print backends compiled into this binary\n"
        "  --precision fp32|fp16|int8 (default fp32)\n"
        "  --cache PATH               engine cache (TensorRT)\n"
        "  --dla-core N               TensorRT DLA core (default -1 = GPU)\n"
        "  --calib-dir DIR            INT8 calibration tensors (*.f32)\n"
        "  --calib-cache PATH         INT8 calibration cache\n"
        "  --workspace-mb N           builder workspace (default 1024)\n"
        "  --device N                 CUDA device (default 0)\n"
        "  --width W --height H       model input size for --input images (default 224)\n"
        "  --mean a,b,c --std a,b,c   normalisation (default ImageNet)\n"
        "  --bgr                      model expects BGR input\n"
        "  --topk K                   classes to print (default 5)\n"
        "  --dump-output PATH         write raw float32 output\n"
        "  --benchmark N              time N iterations after warm-up\n"
        "  --warmup N                 warm-up iterations (default 20)\n"
        "  --result-json PATH         write benchmark result (same schema as scripts/benchmark.py)\n"
        "  --platform-name STR        label recorded in the result\n"
        "  --verbose\n";
}

bool parseTriple(const std::string& s, std::array<float, 3>& out) {
    std::stringstream ss(s);
    std::string tok;
    for (int i = 0; i < 3; ++i) {
        if (!std::getline(ss, tok, ',')) return false;
        try { out[i] = std::stof(tok); } catch (...) { return false; }
    }
    return true;
}

bool parseArgs(int argc, char** argv, Args& a) {
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto val = [&](std::string& dst) {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + k);
            dst = argv[++i];
        };
        auto ival = [&](int& dst) { std::string v; val(v); dst = std::stoi(v); };
        std::string tmp;
        if (k == "--help" || k == "-h") { usage(); std::exit(0); }
        else if (k == "--list-backends") a.list = true;
        else if (k == "--verbose") a.verbose = true;
        else if (k == "--bgr") a.bgr_model = true;
        else if (k == "--backend") val(a.backend);
        else if (k == "--model") val(a.model);
        else if (k == "--input") val(a.input_image);
        else if (k == "--input-tensor") val(a.input_tensor);
        else if (k == "--dump-output") val(a.dump_output);
        else if (k == "--result-json") val(a.result_json);
        else if (k == "--platform-name") val(a.platform_name);
        else if (k == "--precision") val(a.precision);
        else if (k == "--cache") val(a.cache);
        else if (k == "--calib-dir") val(a.calib_dir);
        else if (k == "--calib-cache") val(a.calib_cache);
        else if (k == "--dla-core") ival(a.dla_core);
        else if (k == "--device") ival(a.device);
        else if (k == "--topk") ival(a.topk);
        else if (k == "--benchmark") ival(a.iterations);
        else if (k == "--warmup") ival(a.warmup);
        else if (k == "--width") ival(a.pre.target_width);
        else if (k == "--height") ival(a.pre.target_height);
        else if (k == "--workspace-mb") { val(tmp); a.workspace_mb = std::stoul(tmp); }
        else if (k == "--mean") { val(tmp); if (!parseTriple(tmp, a.pre.mean)) throw std::runtime_error("bad --mean"); }
        else if (k == "--std") { val(tmp); if (!parseTriple(tmp, a.pre.std)) throw std::runtime_error("bad --std"); }
        else throw std::runtime_error("unknown option " + k);
    }
    if (a.bgr_model) a.pre.model_order = ColorOrder::kBGR;
    return true;
}

bool readF32(const std::string& path, std::vector<float>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const auto bytes = static_cast<std::size_t>(f.tellg());
    if (bytes % sizeof(float)) return false;
    out.resize(bytes / sizeof(float));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(bytes));
    return static_cast<bool>(f);
}

std::string isoNowUtc() {
    std::time_t t = std::time(nullptr);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%S+00:00", std::gmtime(&t));
    return buf;
}

std::string jsonEscape(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if (c == '\n') o += "\\n";
        else if (static_cast<unsigned char>(c) < 0x20) o += ' ';
        else o += c;
    }
    return o;
}

void writeSummary(std::ostream& os, const char* key, const LatencySummary& s, bool trailing_comma) {
    os << "  \"" << key << "\": {\"count\": " << s.count << ", \"mean\": " << s.mean << ", \"std\": " << s.std
       << ", \"min\": " << s.min << ", \"p50\": " << s.p50 << ", \"p90\": " << s.p90 << ", \"p99\": " << s.p99
       << ", \"max\": " << s.max << "}" << (trailing_comma ? ",\n" : "\n");
}

}  // namespace

int main(int argc, char** argv) {
    registerBuiltinBackends();
    Args a;
    try {
        parseArgs(argc, argv, a);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        usage();
        return 2;
    }

    const auto names = availableBackends();
    if (a.list) {
        std::cout << "Compiled-in backends:";
        for (const auto& n : names) std::cout << ' ' << n;
        std::cout << (names.empty() ? " (none — reconfigure with e.g. -DENABLE_TENSORRT=ON)" : "") << "\n";
        return 0;
    }
    if (a.backend.empty() || a.model.empty() || (a.input_image.empty() == a.input_tensor.empty())) {
        std::cerr << "error: --backend, --model and exactly one of --input / --input-tensor are required\n";
        usage();
        return 2;
    }

    auto backend = createBackend(a.backend);
    if (!backend) {
        std::cerr << "error: backend '" << a.backend << "' is not compiled into this binary. Available:";
        for (const auto& n : names) std::cerr << ' ' << n;
        std::cerr << (names.empty() ? " (none)" : "") << "\n";
        return 3;
    }

    BackendOptions opt;
    if (!parsePrecision(a.precision, opt.precision)) {
        std::cerr << "error: bad --precision " << a.precision << "\n";
        return 2;
    }
    opt.cache_path = a.cache;
    opt.dla_core = a.dla_core;
    opt.device_id = a.device;
    opt.calibration_dir = a.calib_dir;
    opt.calibration_cache = a.calib_cache;
    opt.workspace_bytes = a.workspace_mb << 20;
    opt.verbose = a.verbose;

    Timer t;
    Status s = backend->loadModel(a.model, opt);
    const double load_ms = t.elapsedMs();
    if (!s) {
        std::cerr << "error: loadModel: " << s.message() << "\n";
        return 4;
    }
    const TensorInfo in = backend->inputInfo().at(0), out = backend->outputInfo().at(0);
    std::cout << "backend=" << backend->name() << " precision=" << toString(opt.precision) << " load_ms=" << load_ms
              << "\n  input  " << in.name << " " << toString(in.data_type) << " " << in.shapeString()
              << "\n  output " << out.name << " " << toString(out.data_type) << " " << out.shapeString() << "\n";

    // Prepare input.
    Image img;
    std::vector<float> input, output;
    if (!a.input_image.empty()) {
        if (in.shape.size() == 4 && in.shape[2] > 0 && in.shape[3] > 0) {
            a.pre.target_height = static_cast<int>(in.shape[2]);
            a.pre.target_width = static_cast<int>(in.shape[3]);
        }
        if (!(s = readPPM(a.input_image, img)) || !(s = preprocessToNCHW(img, a.pre, input))) {
            std::cerr << "error: " << s.message() << "\n";
            return 5;
        }
    } else if (!readF32(a.input_tensor, input)) {
        std::cerr << "error: cannot read float32 tensor " << a.input_tensor << "\n";
        return 5;
    }

    t.reset();
    if (!(s = backend->infer(input, output))) {
        std::cerr << "error: infer: " << s.message() << "\n";
        return 6;
    }
    const double first_ms = t.elapsedMs();

    if (!a.dump_output.empty()) {
        std::ofstream(a.dump_output, std::ios::binary)
            .write(reinterpret_cast<const char*>(output.data()), static_cast<std::streamsize>(output.size() * sizeof(float)));
    }
    if (out.shape.size() == 2 && out.shape[0] == 1) {
        const auto top = topK(softmax(output), static_cast<std::size_t>(a.topk));
        std::cout << "top-" << top.size() << ":";
        for (const auto& c : top) std::cout << "  [" << c.index << "] " << c.score;
        std::cout << "\n";
    }
    std::cout << "first_inference_ms=" << first_ms << "\n";

    if (a.iterations <= 0) return 0;

    // Benchmark: steady-state inference only, and end-to-end (pre + infer + post) when an image is given.
    for (int i = 0; i < a.warmup; ++i) backend->infer(input, output);
    LatencyStats infer_stats, e2e_stats;
    infer_stats.reserve(static_cast<std::size_t>(a.iterations));
    Timer wall;
    for (int i = 0; i < a.iterations; ++i) {
        t.reset();
        if (!(s = backend->infer(input, output))) {
            std::cerr << "error: infer: " << s.message() << "\n";
            return 6;
        }
        infer_stats.add(t.elapsedMs());
    }
    const double wall_s = wall.elapsedMs() / 1000.0;
    if (!img.empty()) {
        std::vector<float> tmp;
        for (int i = 0; i < a.iterations; ++i) {
            t.reset();
            preprocessToNCHW(img, a.pre, tmp);
            backend->infer(tmp, output);
            topK(softmax(output), static_cast<std::size_t>(a.topk));
            e2e_stats.add(t.elapsedMs());
        }
    }
    const auto is = infer_stats.summarize();
    const double thr = a.iterations * static_cast<double>(in.shape.empty() ? 1 : in.shape[0]) / wall_s;
    std::printf("latency_ms p50=%.3f p90=%.3f p99=%.3f mean=%.3f  throughput=%.1f/s  peak_rss=%.0fMB  device_mem=%.1fMB\n",
                is.p50, is.p90, is.p99, is.mean, thr, peakRssMb(), backend->deviceMemoryBytes() / 1048576.0);
    if (!img.empty()) {
        const auto es = e2e_stats.summarize();
        std::printf("end_to_end_ms p50=%.3f p90=%.3f p99=%.3f\n", es.p50, es.p90, es.p99);
    }

    if (!a.result_json.empty()) {
        std::ofstream j(a.result_json);
        j.precision(6);
        j << "{\n  \"schema_version\": 1,\n  \"created_utc\": \"" << isoNowUtc() << "\",\n"
          << "  \"tool\": \"inference_app\",\n"
          << "  \"platform\": {\"name\": \"" << jsonEscape(a.platform_name) << "\"},\n"
          << "  \"backend\": \"" << backend->name() << "\",\n"
          << "  \"precision\": \"" << toString(opt.precision) << "\",\n"
          << "  \"model\": {\"path\": \"" << jsonEscape(a.model) << "\"},\n"
          << "  \"input_shape\": [";
        for (std::size_t i = 0; i < in.shape.size(); ++i) j << (i ? ", " : "") << in.shape[i];
        j << "],\n  \"batch\": " << (in.shape.empty() ? 1 : in.shape[0]) << ",\n"
          << "  \"load_ms\": " << load_ms << ",\n  \"first_inference_ms\": " << first_ms << ",\n"
          << "  \"warmup_iterations\": " << a.warmup << ",\n  \"iterations\": " << a.iterations << ",\n";
        writeSummary(j, "latency_ms", is, true);
        if (!img.empty()) writeSummary(j, "end_to_end_latency_ms", e2e_stats.summarize(), true);
        j << "  \"throughput_fps\": " << thr << ",\n  \"peak_rss_mb\": " << peakRssMb() << ",\n"
          << "  \"device_memory_mb\": " << backend->deviceMemoryBytes() / 1048576.0 << ",\n"
          << "  \"end_to_end\": false,\n  \"accuracy\": null\n}\n";
        std::cout << "result -> " << a.result_json << "\n";
    }
    return 0;
}
