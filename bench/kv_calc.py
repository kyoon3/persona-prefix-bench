"""KV cache memory calculator from a Hugging Face config.json.

  python bench/kv_calc.py --model Qwen/Qwen2.5-7B-Instruct --post-tokens 1500 \
      --suffix-tokens 150 --personas 100 --kv-budget-gib 4.5

KV bytes/token = 2 (K,V) * layers * kv_heads * head_dim * bytes_per_elem
Output tokens are per request and never shared; pass --output-tokens to include them.
"""
from __future__ import annotations

import argparse
import json
import os

from huggingface_hub import hf_hub_download

GIB = 2 ** 30


def load_config(model: str) -> dict:
    # Accept a local model folder as well as a Hub repo id.
    path = os.path.join(model, "config.json") if os.path.isdir(model) else hf_hub_download(model, "config.json")
    with open(path) as f:
        return json.load(f)


def kv_bytes_per_token(cfg: dict, bytes_per_elem: float) -> tuple[float, dict]:
    layers = cfg["num_hidden_layers"]
    q_heads = cfg["num_attention_heads"]
    kv_heads = cfg.get("num_key_value_heads", q_heads)
    head_dim = cfg.get("head_dim") or cfg["hidden_size"] // q_heads
    per_tok = 2 * layers * kv_heads * head_dim * bytes_per_elem
    return per_tok, {"layers": layers, "q_heads": q_heads, "kv_heads": kv_heads, "head_dim": head_dim}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--bytes-per-elem", type=float, default=2.0, help="2=bf16/fp16, 1=fp8 KV")
    ap.add_argument("--post-tokens", type=int, default=1500)
    ap.add_argument("--suffix-tokens", type=int, default=150, help="persona + instruction tokens")
    ap.add_argument("--output-tokens", type=int, default=0)
    ap.add_argument("--personas", type=int, default=100)
    ap.add_argument("--kv-budget-gib", type=float, default=None,
                    help="KV cache space; read it from the vLLM startup log")
    a = ap.parse_args()

    cfg = load_config(a.model)
    per_tok, s = kv_bytes_per_token(cfg, a.bytes_per_elem)
    no_gqa = 2 * s["layers"] * s["q_heads"] * s["head_dim"] * a.bytes_per_elem
    print(f"model={a.model} {s}")
    print(f"KV per token: {per_tok / 1024:.1f} KiB (without GQA it would be {no_gqa / 1024:.1f} KiB)")

    per_req_private = a.suffix_tokens + a.output_tokens
    no_share_tok = a.personas * (a.post_tokens + per_req_private)
    share_tok = a.post_tokens + a.personas * per_req_private
    print(f"\nscenario: post={a.post_tokens}, suffix={a.suffix_tokens}, output={a.output_tokens}, "
          f"personas={a.personas}")
    print(f"  no sharing : {no_share_tok:>9,d} tokens -> {no_share_tok * per_tok / GIB:7.2f} GiB")
    print(f"  prefix share: {share_tok:>9,d} tokens -> {share_tok * per_tok / GIB:7.2f} GiB")
    print(f"  ratio      : {no_share_tok / share_tok:.1f}x")

    if a.kv_budget_gib:
        budget_tok = a.kv_budget_gib * GIB / per_tok
        fit_no = int(budget_tok // (a.post_tokens + per_req_private))
        fit_sh = int((budget_tok - a.post_tokens) // per_req_private) if budget_tok > a.post_tokens else 0
        print(f"\nKV budget {a.kv_budget_gib} GiB = {budget_tok:,.0f} tokens")
        print(f"  concurrent personas that fit, no sharing : {fit_no}")
        print(f"  concurrent personas that fit, prefix share: {fit_sh}")


if __name__ == "__main__":
    main()
