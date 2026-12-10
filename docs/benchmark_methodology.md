# Benchmark methodology

## What is measured

| Metric | Where | Notes |
|---|---|---|
| Model load / engine build | `load_ms` | Includes TensorRT engine build when there is no cache. Report cached and uncached runs separately. |
| First inference | `first_inference_ms` | Lazy initialisation, CUDA context, kernel selection. |
| Warm-up | `warmup_iterations` | Excluded from statistics. |
| Steady-state latency | `latency_ms.{p50,p90,p99,mean,std,min,max}` | Model only: host→device copy + execute + device→host. Percentiles use linear interpolation (NumPy default) in both C++ and Python. |
| End-to-end latency | `end_to_end_latency_ms` | C++ app with `--input <image>`: preprocess + infer + softmax/top-k. Image decoding is not included. |
| Throughput | `throughput_fps` | iterations × batch / wall time of the timed loop. Batch 1, synchronous — not a max-throughput figure. |
| Memory | `peak_rss_mb`, `device_memory_mb` | Process peak RSS (getrusage) and the engine's activation memory plus I/O buffers. On Jetson, CPU and GPU share DRAM; also watch `tegrastats`. |
| Accuracy | `accuracy` / `tests/numerical` | Max abs error, cosine similarity and top-1 agreement vs the PyTorch FP32 reference. |

## Conditions to control and record

- **Power mode and clocks**: `sudo nvpmodel -q`; lock with `sudo jetson_clocks`
  (and record that you did). Unlocked DVFS clocks give unstable p99.
- **Thermal state**: note starting temperature; the Python benchmark records
  thermal zones automatically on Jetson. Long runs can throttle.
- **Background load**: no other GPU work; desktop disabled if possible.
- **Versions**: L4T/JetPack, CUDA, TensorRT, model hash, git revision (packaging records these).
- **Input**: shape, batch, precision, DLA vs GPU.

## Procedure

1. Rebuild the engine (delete the cache) for each precision being compared.
2. Warm-up ≥ 50 iterations, then ≥ 1000 timed iterations.
3. Repeat the whole run at least 3 times; report the median of the p50s and
   the worst p99, or all runs.
4. Run the numerical test for the same engine — a fast but wrong engine is not a result.
5. Generate the table with `scripts/benchmark.py report`; keep the raw JSONs
   in `benchmarks/results/`.

## Rules for publishing numbers

- Only numbers measured on the named hardware. No estimates, no numbers
  copied from vendor material into the results table.
- Every number links to its raw JSON.
- Compare precisions/backends only under the same conditions.

## Reference run (host CPU, not a target result)

`benchmarks/reports/summary.md` in this repository contains one ONNX Runtime
CPU run of the demo `tiny_cnn` from the development container. It shows the
report format and is **not** an embedded result.
