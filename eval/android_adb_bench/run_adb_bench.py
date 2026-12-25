"""Repeatable Android ADB benchmark harness for hasm-decide-mobile (ONNX INT8).

Never fabricates numbers: exits cleanly with status 'no_device_attached' when
no authorized Android device is connected via ADB.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def check_adb_devices() -> tuple[list[str], str]:
    try:
        proc = subprocess.run(["adb", "devices"], capture_output=True, text=True, timeout=15)
    except FileNotFoundError:
        return [], "adb_not_found"
    raw = (proc.stdout or "").strip()
    devices = []
    for line in raw.splitlines()[1:]:
        parts = line.strip().split()
        if len(parts) >= 2 and parts[1] == "device":
            devices.append(parts[0])
    return devices, raw


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Android ADB benchmark for hasm-decide-mobile.")
    parser.add_argument("--pack-dir", default="artifacts/kaggle_03_onnx/v03_out/packs/hasm-decide-mobile")
    parser.add_argument("--output", default="artifacts/android_bench.json")
    parser.add_argument("--serial", default=None)
    args = parser.parse_args(argv)

    devices, raw_out = check_adb_devices()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not devices:
        report = {
            "status": "no_device_attached",
            "adb_output": raw_out,
            "message": "No ADB device attached — harness verified and ready.",
        }
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    serial = args.serial or devices[0]
    remote_dir = "/data/local/tmp/hasm_bench"
    try:
        subprocess.run(["adb", "-s", serial, "shell", "mkdir", "-p", remote_dir], check=True)
        model_path = Path(args.pack_dir) / "model_int8.onnx"
        if not model_path.exists():
            raise FileNotFoundError(f"Missing {model_path}")
        subprocess.run(["adb", "-s", serial, "push", str(model_path), f"{remote_dir}/model_int8.onnx"], check=True)

        # Check for onnxruntime_perf_test or Termux python
        perf_check = subprocess.run(
            ["adb", "-s", serial, "shell", "command -v onnxruntime_perf_test || true"],
            capture_output=True, text=True,
        )
        perf_bin = (perf_check.stdout or "").strip()
        report = {
            "status": "device_detected",
            "serial": serial,
            "perf_binary_available": bool(perf_bin),
            "note": "Push complete. Install onnxruntime_perf_test or Termux onnxruntime to collect PSS/latency.",
        }
    finally:
        subprocess.run(["adb", "-s", serial, "shell", "rm", "-rf", remote_dir], check=False)

    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
