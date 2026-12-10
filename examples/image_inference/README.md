# Image inference example

`sample.ppm` is a synthetic 320×240 gradient (no licensing concerns). With the
demo `tiny_cnn` model the predicted class is meaningless; the example exists to
exercise load → preprocess → infer → postprocess → benchmark on a real backend.

```bash
# 1. export (any host)
python scripts/export_onnx.py --output models/onnx/model.onnx

# 2. on the Jetson
cmake -S . -B build -DENABLE_TENSORRT=ON && cmake --build build -j
./build/inference_app --backend tensorrt --model models/onnx/model.onnx \
    --precision fp16 --cache models/artifacts/model_fp16.engine \
    --input examples/image_inference/sample.ppm --topk 3

# 3. add a benchmark run
./build/inference_app ... --benchmark 1000 --warmup 50 \
    --platform-name "Jetson AGX Orin 64GB, MAXN" \
    --result-json benchmarks/results/tensorrt_fp16.json
```

To use your own photos, convert them to PPM first:

```bash
python -c "from PIL import Image; Image.open('cat.jpg').convert('RGB').save('cat.ppm')"
```
