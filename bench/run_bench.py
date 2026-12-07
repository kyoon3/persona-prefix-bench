"""Benchmark client for a running vLLM OpenAI-compatible server.

Sends the persona workload, measures per-request TTFT / TPOT / E2E from the stream,
records cached prompt tokens (needs server flag --enable-prompt-tokens-details),
and scrapes /metrics before and after each trial for prefix-cache and preemption counters.

Example:
  python bench/run_bench.py --base-url http://localhost:8000 --model Qwen/Qwen2.5-7B-Instruct \
      --label apc_on --layout post_first --post-tokens 512 1500 3000 --personas 100 \
      --trials 3 --concurrency 100 --out results/raw/apc_on_post_first.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time

import aiohttp
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from workload import build_requests, common_prefix_tokens  # noqa: E402

METRIC_KEYS = ("prefix_cache_hits", "prefix_cache_queries", "preempt", "kv_cache_usage",
               "gpu_cache_usage", "num_requests_running", "num_requests_waiting")
_LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+eE0-9.]+|NaN|\+Inf|-Inf)$")


async def scrape_metrics(session: aiohttp.ClientSession, base_url: str) -> dict[str, float]:
    """Sum every vLLM metric whose name contains one of METRIC_KEYS (across label sets)."""
    try:
        async with session.get(f"{base_url}/metrics", timeout=aiohttp.ClientTimeout(total=10)) as r:
            text = await r.text()
    except Exception as e:  # metrics are optional; never fail the run because of them
        print(f"[warn] /metrics scrape failed: {e}", file=sys.stderr)
        return {}
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = _LINE.match(line.strip())
        if not m:
            continue
        name, val = m.group(1), m.group(3)
        if name.endswith(("_created",)):
            continue
        if any(k in name for k in METRIC_KEYS):
            try:
                out[name] = out.get(name, 0.0) + float(val)
            except ValueError:
                pass
    return out


async def sample_gauges(session, base_url, stop: asyncio.Event, interval: float = 0.5) -> dict:
    """Poll /metrics during a trial and keep the peak of each gauge.

    Before/after deltas only work for counters. Gauges like num_requests_running/waiting and
    kv_cache_usage need sampling: when KV is short, vLLM keeps new requests *waiting* (queued)
    rather than preempting running ones, so the peak of `running` is the observed concurrency
    that KV allowed (compare with kv_calc.py's "concurrent personas that fit").
    """
    peaks: dict[str, float] = {}
    n = 0
    while not stop.is_set():
        m = await scrape_metrics(session, base_url)
        n += 1
        for k, v in m.items():
            if any(g in k for g in ("num_requests_running", "num_requests_waiting",
                                    "kv_cache_usage", "gpu_cache_usage")):
                peaks[k] = max(peaks.get(k, float("-inf")), v)
        try:
            await asyncio.wait_for(stop.wait(), timeout=interval)
        except asyncio.TimeoutError:
            pass
    peaks["_samples"] = n
    return peaks


async def one_request(session, base_url, model, req, max_tokens, sem, t0_trial):
    payload = {
        "model": model,
        "prompt": req.prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,  # vLLM extension: fixed output length -> comparable TPOT
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    async with sem:
        t_send = time.perf_counter()
        ttft = None
        n_chunks = 0
        usage = None
        err = None
        try:
            async with session.post(f"{base_url}/v1/completions", json=payload) as resp:
                if resp.status != 200:
                    err = f"HTTP {resp.status}: {(await resp.text())[:300]}"
                else:
                    async for raw in resp.content:
                        line = raw.decode("utf-8", "ignore").strip()
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        chunk = json.loads(data)
                        if chunk.get("usage"):
                            usage = chunk["usage"]
                        choices = chunk.get("choices") or []
                        if choices and choices[0].get("text"):
                            n_chunks += 1
                            if ttft is None:
                                ttft = time.perf_counter() - t_send
        except Exception as e:
            err = repr(e)
        t_end = time.perf_counter()

    rec = {
        "trial": req.trial, "persona_idx": req.persona_idx, "layout": req.layout,
        "send_offset_s": t_send - t0_trial,
        "ttft_s": ttft, "e2e_s": t_end - t_send, "n_text_chunks": n_chunks, "error": err,
    }
    if usage:
        rec["prompt_tokens"] = usage.get("prompt_tokens")
        rec["completion_tokens"] = usage.get("completion_tokens")
        details = usage.get("prompt_tokens_details") or {}
        rec["cached_tokens"] = details.get("cached_tokens")
    ct = rec.get("completion_tokens") or 0
    if ttft is not None and ct and ct > 1:
        rec["tpot_s"] = (rec["e2e_s"] - ttft) / (ct - 1)
    return rec


async def run(args):
    tok = AutoTokenizer.from_pretrained(args.tokenizer or args.model)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    timeout = aiohttp.ClientTimeout(total=args.request_timeout)
    connector = aiohttp.TCPConnector(limit=0)
    with open(args.out, "a", encoding="utf-8") as fout:
      async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        for post_tokens in args.post_tokens:
            for trial in range(args.trials):
                trial_id = args.trial_offset + trial
                reqs = build_requests(tok, args.layout, post_tokens, args.personas, trial_id,
                                      seed_base=args.seed_base + post_tokens * 100)
                shared = common_prefix_tokens(tok, [r.prompt for r in reqs])
                prompt_lens = [len(tok.encode(r.prompt, add_special_tokens=False)) for r in reqs]
                sem = asyncio.Semaphore(args.concurrency)

                m_before = await scrape_metrics(session, args.base_url)
                stop = asyncio.Event()
                sampler = asyncio.create_task(sample_gauges(session, args.base_url, stop))
                t0 = time.perf_counter()
                results = []
                if args.warmup_first:
                    # Send persona 0 alone so its prefix is computed and cached before the burst.
                    results.append(await one_request(session, args.base_url, args.model, reqs[0],
                                                     args.max_tokens, sem, t0))
                    rest = reqs[1:]
                else:
                    rest = reqs
                results += await asyncio.gather(*[
                    one_request(session, args.base_url, args.model, r, args.max_tokens, sem, t0)
                    for r in rest])
                wall = time.perf_counter() - t0
                stop.set()
                gauge_peaks = await sampler
                m_after = await scrape_metrics(session, args.base_url)
                delta = {k: m_after.get(k, 0.0) - m_before.get(k, 0.0)
                         for k in set(m_before) | set(m_after)}

                meta = {
                    "label": args.label, "layout": args.layout, "post_tokens": post_tokens,
                    "personas": args.personas, "concurrency": args.concurrency,
                    "max_tokens": args.max_tokens, "warmup_first": args.warmup_first,
                    "trial": trial_id, "trial_wall_s": wall,
                    "shared_prefix_tokens_est": shared,
                    "prompt_tokens_est_mean": sum(prompt_lens) / len(prompt_lens),
                    "metrics_delta": delta, "metrics_after": m_after, "gauge_peaks": gauge_peaks,
                }
                fout.write(json.dumps({"type": "trial", **meta}, ensure_ascii=False) + "\n")
                for r in results:
                    fout.write(json.dumps({"type": "request", **{k: meta[k] for k in (
                        "label", "layout", "post_tokens", "personas", "concurrency",
                        "max_tokens", "warmup_first")}, **r}, ensure_ascii=False) + "\n")
                fout.flush()
                errs = sum(1 for r in results if r["error"])
                ttfts = sorted(r["ttft_s"] for r in results if r["ttft_s"] is not None)
                med = ttfts[len(ttfts) // 2] if ttfts else float("nan")
                print(f"[{args.label}/{args.layout}] post={post_tokens} trial={trial_id} "
                      f"wall={wall:.2f}s median_ttft={med * 1000:.0f}ms errors={errs} "
                      f"shared_prefix~{shared}tok", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--label", required=True, help="e.g. apc_on / apc_off")
    ap.add_argument("--layout", choices=["post_first", "persona_first"], required=True)
    ap.add_argument("--post-tokens", type=int, nargs="+", default=[512, 1500, 3000])
    ap.add_argument("--personas", type=int, default=100)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--trial-offset", type=int, default=0)
    ap.add_argument("--seed-base", type=int, default=1000)
    ap.add_argument("--concurrency", type=int, default=100)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--warmup-first", action="store_true")
    ap.add_argument("--request-timeout", type=float, default=1800)
    ap.add_argument("--out", required=True)
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
