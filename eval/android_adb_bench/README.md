# Android ADB Benchmark Harness (`hasm-decide-mobile`)

Repeatable benchmark script for measuring cold/warm latency and Peak `PSS` (MB) of `hasm-decide-mobile/model_int8.onnx` on a connected Android device.

## Prerequisites
- Authorized Android device visible in `adb devices` (`device` state).
- Either `onnxruntime_perf_test` (Android ARM64) or Termux Python with `onnxruntime`.

## Usage
```bash
python eval/android_adb_bench/run_adb_bench.py --pack-dir artifacts/kaggle_03_onnx/v03_out/packs/hasm-decide-mobile --output reports/v03_onnx/android_bench.json
```

The script automatically pushes to `/data/local/tmp/hasm_bench/`, checks runtime availability, and cleans up `/data/local/tmp/hasm_bench/` afterward. If no device is attached, it exits cleanly with `"status": "no_device_attached"`.
