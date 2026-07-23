#!/usr/bin/env bash
# 压测矩阵一键跑
# 用法：
#   bash bench/run_matrix.sh base     # Day 2 基准：并发扫描，找延迟拐点
#   bash bench/run_matrix.sh long     # Day 3 长输入（prefill 压力）
#   bash bench/run_matrix.sh decode   # Day 3 长输出（decode 压力）

set -euo pipefail

MODE="${1:-base}"
BASE_URL="${BASE_URL:-http://localhost:8000}"
MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
BENCH="python bench/bench.py --base-url ${BASE_URL} --model ${MODEL}"

# 每档请求数 = 并发 × 4，保证每条并发链路至少跑 4 轮，减少抖动
run_sweep () {
  local input_len=$1 output_len=$2 csv=$3
  for c in 1 2 4 8 16 32 64; do
    echo ""
    echo "########## 并发 ${c} | input ${input_len} | output ${output_len} ##########"
    ${BENCH} --concurrency "${c}" --num-requests $((c * 4)) \
      --input-len "${input_len}" --output-len "${output_len}" --csv "${csv}"
    sleep 5   # 让服务端队列排空，避免上一轮影响下一轮
  done
}

case "${MODE}" in
  base)
    echo ">>> 基准矩阵：input 512 / output 256，并发 1→64"
    run_sweep 512 256 data/base.csv
    ;;
  long)
    echo ">>> 长输入矩阵（prefill 压力）"
    run_sweep 2048 256 data/long_input_2048.csv
    run_sweep 4096 256 data/long_input_4096.csv
    ;;
  decode)
    echo ">>> 长输出矩阵（decode 压力）"
    run_sweep 512 1024 data/long_output.csv
    ;;
  *)
    echo "未知模式: ${MODE}（可选 base / long / decode）"; exit 1
    ;;
esac

echo ""
echo "完成。数据在 data/ 下，记得连同 GPU 采样 CSV 一起提交。"
