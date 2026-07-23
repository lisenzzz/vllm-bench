#!/usr/bin/env python3
"""
GPU 指标采样器（DCGM 在容器里跑不通时的轻量兜底方案）

压测时另开一个终端跑它，结束后 Ctrl-C，得到一份带时间戳的 GPU 曲线，
和压测 CSV 按时间对齐，就能画出「并发上升 → 显存/利用率怎么变」。

用法：
  python bench/gpu_sampler.py --interval 1 --csv data/gpu_base.csv
"""
import argparse
import csv
import os
import subprocess
import time

FIELDS = "timestamp,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--interval", type=float, default=1.0, help="采样间隔秒")
    p.add_argument("--csv", default="data/gpu.csv")
    args = p.parse_args()

    os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
    query = "utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw"

    print(f"采样中，间隔 {args.interval}s → {args.csv}（Ctrl-C 停止）")
    with open(args.csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(FIELDS.split(","))
        f.flush()
        try:
            while True:
                out = subprocess.run(
                    ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, check=True,
                ).stdout.strip()
                for line in out.splitlines():
                    vals = [v.strip() for v in line.split(",")]
                    w.writerow([round(time.time(), 2)] + vals)
                f.flush()
                time.sleep(args.interval)
        except KeyboardInterrupt:
            print(f"\n已停止，数据写入 {args.csv}")


if __name__ == "__main__":
    main()
