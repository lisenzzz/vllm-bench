#!/usr/bin/env bash
# vLLM 推理服务启动脚本
# 用法：bash deploy/serve.sh [模型路径或名称]
# 参数全部带注释——面试被问到任何一个都要能说出为什么这么设

set -euo pipefail

MODEL="${1:-Qwen/Qwen2.5-7B-Instruct}"
PORT="${PORT:-8000}"

# --- 关键参数说明（改这里做对照实验）---
# gpu-memory-utilization: vLLM 预占的显存比例。0.9 = 拿走 90% 显存做权重 + KV cache 池。
#   调低 → KV cache 池变小 → 能并发的 token 数变少 → 吞吐下降。Day 3 用 0.7 vs 0.9 做对照。
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.9}"

# max-num-seqs: 单个 batch 最多同时跑多少条序列（continuous batching 的批上限）。
#   调小 → 逼近静态小批量的行为 → 用来验证 continuous batching 的吞吐优势。
MAX_NUM_SEQS="${MAX_NUM_SEQS:-256}"

# max-model-len: 上下文长度上限。设小可以省 KV cache 预算；设太小会截断长输入测试。
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"

# enable-chunked-prefill: 把长 prefill 切块，与 decode 交错执行，避免长输入把 decode 饿死。
#   Day 5 对照实验项：开/关看长输入下 TTFT 与 TPOT 怎么变。
CHUNKED_PREFILL="${CHUNKED_PREFILL:-}"

EXTRA_ARGS=""
if [ "${CHUNKED_PREFILL}" = "on" ]; then
  EXTRA_ARGS="${EXTRA_ARGS} --enable-chunked-prefill"
elif [ "${CHUNKED_PREFILL}" = "off" ]; then
  EXTRA_ARGS="${EXTRA_ARGS} --no-enable-chunked-prefill"
fi

echo "=== 启动配置 ==="
echo "模型:              ${MODEL}"
echo "端口:              ${PORT}"
echo "显存占用比例:      ${GPU_MEM_UTIL}"
echo "最大并发序列数:    ${MAX_NUM_SEQS}"
echo "最大上下文长度:    ${MAX_MODEL_LEN}"
echo "额外参数:          ${EXTRA_ARGS:-无}"
echo "================"
echo "启动前显存基线："
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true
echo ""

# 启动后用 /metrics 看 Prometheus 指标，用 /v1/models 确认模型已加载
vllm serve "${MODEL}" \
  --port "${PORT}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --disable-log-requests \
  ${EXTRA_ARGS}
