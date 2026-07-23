#!/usr/bin/env python3
"""
vLLM 推理服务异步压测脚本（自写版，面试要能讲清实现）

测什么：
  TTFT  (Time To First Token)   —— 首 token 延迟，反映 prefill 阶段耗时
  TPOT  (Time Per Output Token) —— 每输出 token 耗时，反映 decode 阶段速度
  E2E                            —— 端到端延迟
  吞吐  (req/s, output tok/s)

为什么用流式：只有 stream=True 才能测到 TTFT，否则拿到的只是 E2E。
为什么 ignore_eos：强制每条请求输出固定 token 数，否则各请求输出长度不一，
                   吞吐和 TPOT 没有可比性。这是压测的基本控制变量手段。

用法：
  python bench/bench.py --concurrency 16 --num-requests 64 \
      --input-len 512 --output-len 256 --csv data/result.csv
"""
import argparse
import asyncio
import csv
import json
import os
import statistics
import time

import aiohttp


def pct(values, p):
    """取百分位。values 需非空。"""
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def build_prompt(target_tokens):
    """
    构造约 target_tokens 长度的输入。
    用中英混合的重复文本近似，真实 prompt token 数以服务端返回的 usage 为准
    （脚本会打印实测值，报告里写实测值而不是这里的估计值）。
    """
    seed = ("请阅读以下材料并作答。The quick brown fox jumps over the lazy dog. "
            "系统性能测试需要控制变量，包括输入长度、输出长度与并发数。")
    # 粗估每段 seed 约 40 token，向上取整拼接
    repeat = max(1, target_tokens // 40 + 1)
    return (seed * repeat)[: target_tokens * 3]  # 字符数留冗余，超出部分由模型截断


async def one_request(session, url, model, prompt, output_len, results, sem, idx):
    """单条请求：流式接收，记录 TTFT / TPOT / E2E。"""
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": output_len,
        "min_tokens": output_len,   # 配合 ignore_eos 锁定输出长度
        "ignore_eos": True,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    async with sem:
        start = time.perf_counter()
        ttft = None
        n_tokens = 0
        prompt_tokens = None
        try:
            async with session.post(url, json=payload) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    results.append({"idx": idx, "ok": 0, "err": f"HTTP {resp.status}: {body[:200]}"})
                    return
                async for raw in resp.content:
                    line = raw.decode("utf-8").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    # usage 块（最后一帧）不含新 token，只取 prompt_tokens
                    if chunk.get("usage"):
                        prompt_tokens = chunk["usage"].get("prompt_tokens")
                    choices = chunk.get("choices") or []
                    if choices and choices[0].get("text"):
                        if ttft is None:
                            ttft = time.perf_counter() - start
                        n_tokens += 1
        except Exception as e:  # noqa: BLE001 压测脚本，异常直接记录不中断整轮
            results.append({"idx": idx, "ok": 0, "err": f"{type(e).__name__}: {e}"})
            return

        e2e = time.perf_counter() - start
        if ttft is None or n_tokens == 0:
            results.append({"idx": idx, "ok": 0, "err": "无输出 token"})
            return
        # TPOT: 首 token 之后的平均每 token 耗时
        tpot = (e2e - ttft) / max(1, n_tokens - 1)
        results.append({
            "idx": idx, "ok": 1, "err": "",
            "ttft": ttft, "tpot": tpot, "e2e": e2e,
            "out_tokens": n_tokens, "prompt_tokens": prompt_tokens or 0,
        })


async def run(args):
    url = f"{args.base_url}/v1/completions"
    prompt = build_prompt(args.input_len)
    sem = asyncio.Semaphore(args.concurrency)
    results = []

    timeout = aiohttp.ClientTimeout(total=args.timeout)
    conn = aiohttp.TCPConnector(limit=args.concurrency * 2)
    async with aiohttp.ClientSession(timeout=timeout, connector=conn) as session:
        # 预热：避免第一条请求的冷启动污染数据
        if args.warmup:
            warm = []
            await one_request(session, url, args.model, prompt, 8, warm, sem, -1)

        wall_start = time.perf_counter()
        tasks = [
            asyncio.create_task(
                one_request(session, url, args.model, prompt, args.output_len, results, sem, i)
            )
            for i in range(args.num_requests)
        ]
        await asyncio.gather(*tasks)
        wall = time.perf_counter() - wall_start

    ok = [r for r in results if r["ok"] == 1]
    failed = len(results) - len(ok)
    if not ok:
        print("!! 全部请求失败，检查服务是否启动：", results[:3])
        return

    ttfts = [r["ttft"] for r in ok]
    tpots = [r["tpot"] for r in ok]
    e2es = [r["e2e"] for r in ok]
    total_out = sum(r["out_tokens"] for r in ok)
    actual_prompt_tokens = ok[0]["prompt_tokens"]

    row = {
        "concurrency": args.concurrency,
        "num_requests": args.num_requests,
        "input_len_target": args.input_len,
        "input_len_actual": actual_prompt_tokens,
        "output_len": args.output_len,
        "ok": len(ok),
        "failed": failed,
        "wall_s": round(wall, 3),
        "req_per_s": round(len(ok) / wall, 3),
        "out_tok_per_s": round(total_out / wall, 1),
        "ttft_p50": round(pct(ttfts, 50), 4),
        "ttft_p99": round(pct(ttfts, 99), 4),
        "tpot_p50": round(pct(tpots, 50), 5),
        "tpot_p99": round(pct(tpots, 99), 5),
        "e2e_p50": round(pct(e2es, 50), 3),
        "e2e_p99": round(pct(e2es, 99), 3),
        "ttft_mean": round(statistics.mean(ttfts), 4),
        "e2e_mean": round(statistics.mean(e2es), 3),
    }

    print("\n=== 结果 ===")
    for k, v in row.items():
        print(f"{k:>18}: {v}")

    if args.csv:
        os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
        exists = os.path.exists(args.csv)
        with open(args.csv, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not exists:
                w.writeheader()
            w.writerow(row)
        print(f"\n已追加到 {args.csv}")


def main():
    p = argparse.ArgumentParser(description="vLLM 异步压测")
    p.add_argument("--base-url", default="http://localhost:8000")
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--concurrency", type=int, default=8, help="并发数")
    p.add_argument("--num-requests", type=int, default=32, help="总请求数")
    p.add_argument("--input-len", type=int, default=512, help="目标输入 token 数")
    p.add_argument("--output-len", type=int, default=256, help="固定输出 token 数")
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--csv", default="", help="结果追加到该 CSV")
    p.add_argument("--warmup", action="store_true", default=True)
    args = p.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
