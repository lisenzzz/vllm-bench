# vLLM 单机推理服务：部署、压测与容量规划

在单张 [卡型待填] 上部署 Qwen2.5-7B（vLLM），系统性测量不同并发 / 输入输出长度下的吞吐与延迟特征，
定位延迟拐点与瓶颈成因，并给出显存分解与容量规划推演。

> 状态：脚手架就绪，实测数据待回填（占位符统一用 `[待填]`）。

## 快速开始

```bash
# 1) 起服务（GPU 机器上）
bash deploy/serve.sh Qwen/Qwen2.5-7B-Instruct

# 2) 另开终端：采 GPU 曲线
python bench/gpu_sampler.py --interval 1 --csv data/gpu_base.csv

# 3) 再开终端：跑压测矩阵
pip install aiohttp
bash bench/run_matrix.sh base       # 并发 1→64 扫描
bash bench/run_matrix.sh long       # 长输入（prefill 压力）
bash bench/run_matrix.sh decode     # 长输出（decode 压力）

# 4) 可选：监控面板
cd deploy/monitoring && docker compose up -d      # Grafana :3000，导入 dashboards/vllm.json
```

## 环境与方法

| 项 | 值 |
|---|---|
| GPU | [待填：4090 24G / A10 24G] |
| 模型 | Qwen2.5-7B-Instruct（FP16） |
| 推理框架 | vLLM [待填版本] |
| 关键参数 | `gpu-memory-utilization=0.9`、`max-num-seqs=256`、`max-model-len=8192` |
| 压测口径 | 流式请求测 TTFT；`ignore_eos + min_tokens` 锁定输出长度；每档请求数 = 并发 × 4 |

指标定义：**TTFT** 首 token 延迟（prefill）｜**TPOT** 每输出 token 耗时（decode）｜**E2E** 端到端。

## 一、基准结果（input 512 / output 256）

| 并发 | 吞吐 req/s | 输出 tok/s | TTFT P50 | TTFT P99 | TPOT P50 | E2E P99 | KV cache 峰值 |
|---|---|---|---|---|---|---|---|
| 1 | [待填] | | | | | | |
| 2 | | | | | | | |
| 4 | | | | | | | |
| 8 | | | | | | | |
| 16 | | | | | | | |
| 32 | | | | | | | |
| 64 | | | | | | | |

**延迟拐点**：出现在并发 [待填]，此时 P99 TTFT 由 [待填] 跃升至 [待填]。

## 二、拐点分析：瓶颈到底在哪

拐点处观察到的现象（对照 Grafana 面板与 GPU 采样）：
- `num_requests_waiting` 从 0 开始堆积 → [待填]
- `gpu_cache_usage_perc` 达到 [待填] → KV cache 池是否耗尽
- GPU 利用率 [待填] → 判断是算力受限还是显存/调度受限

结论：[待填——瓶颈是 KV cache 容量导致的排队，还是 decode 阶段的显存带宽]

## 三、显存去哪了

| 去向 | 理论估算 | 实测 |
|---|---|---|
| FP16 权重 | 7.6B × 2B ≈ 15.2 GB | [待填] |
| KV cache 池 | (0.9 × 24G) − 权重 ≈ [待填] | [待填] |
| 激活与框架开销 | | [待填] |

KV cache 每 token 开销 = 2（K/V）× 层数 × KV 头数 × head_dim × 2 字节
→ Qwen2.5-7B（GQA）代入：[待填] KB/token → 单卡可缓存约 [待填] token。

理论估算与实测的差异及原因：[待填]

## 四、变量对照

| 实验 | 配置 | 结论 |
|---|---|---|
| 长输入 | input 2048 / 4096 | TTFT 变化 [待填]，TPOT 变化 [待填] |
| 长输出 | output 1024 | [待填] |
| batch 上限 | `max-num-seqs` 小 vs 大 | continuous batching 的吞吐优势 [待填] 倍 |
| 显存比例 | `gpu-memory-utilization` 0.7 vs 0.9 | KV cache 池缩小对吞吐的影响 [待填] |

## 五、容量规划推演

给定 SLA：P99 TTFT < [待填] s、P99 E2E < [待填] s
→ 单卡可承载并发 [待填]、约 [待填] QPS
→ 支撑 [待填] QPS 需 [待填] 张卡（含 [待填]% 余量）

## 六、扩展到多卡 / 多机的方案

结合此前在推荐平台做集群调度与服务治理的经验：
- **实例级负载均衡**：推理实例间的流量分配不能用朴素轮询——各请求的输出长度差异极大，
  按「当前 running 序列数 / KV cache 占用」做加权更合理。（此前在推荐链路用 SWRR 替换 Random
  解决秒级不均，同一套思路，但 GPU 侧的权重信号要换成显存与序列数。）
- **KV cache 感知路由**：同一会话/前缀路由到同一实例，命中 prefix cache 省掉重复 prefill。
- **分时复用与错峰**：在线推理集群夜间缩容、把卡腾给离线任务——这与我此前做过的
  GPU 夜间腾挪是同一件事，区别是 LLM 推理的显存不可超卖，缩容前必须等待在途请求排空。
- **容量与故障处置**：坏卡摘流 → 迁移 → 下线；扩缩容依据从 CPU 负载换成 KV cache 占用与排队长度。

## 七、局限与下一步
- 单机单卡，未验证 TP/PP 多卡并行
- 未做量化（AWQ/GPTQ）对照 [若 Day 5 完成则回填]
- 压测负载为固定长度合成请求，与真实业务的长度分布有差异

## 目录结构
```
deploy/serve.sh                     vLLM 启动（参数含注释）
deploy/monitoring/                  Prometheus + Grafana + DCGM
bench/bench.py                      异步压测（TTFT/TPOT/E2E → CSV）
bench/run_matrix.sh                 压测矩阵：base / long / decode
bench/gpu_sampler.py                nvidia-smi 采样兜底
dashboards/vllm.json                Grafana 面板
data/                               原始结果 CSV
report/figures/                     曲线图与面板截图
```
