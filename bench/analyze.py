"""Summarize results/raw/*.jsonl into a table and plots.

  python bench/analyze.py --raw results/raw --out results
Writes results/summary.csv, results/summary.md, results/plots/*.png
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import statistics as st
from collections import defaultdict


def pct(xs, p):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def load(raw_dir):
    reqs, trials = [], []
    for path in sorted(glob.glob(os.path.join(raw_dir, "*.jsonl"))):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                (trials if r.get("type") == "trial" else reqs).append(r)
    return reqs, trials


def key(r):
    return (r["label"], r["layout"], r["post_tokens"], r["concurrency"], bool(r.get("warmup_first")))


def summarize(reqs, trials):
    g_req, g_tr = defaultdict(list), defaultdict(list)
    for r in reqs:
        g_req[key(r)].append(r)
    for t in trials:
        g_tr[key(t)].append(t)
    rows = []
    for k in sorted(g_req):
        rs = g_req[k]
        ok = [r for r in rs if not r.get("error") and r.get("ttft_s") is not None]
        ts = g_tr.get(k, [])
        ttft = [r["ttft_s"] * 1000 for r in ok]
        tpot = [r["tpot_s"] * 1000 for r in ok if r.get("tpot_s") is not None]
        cached = [r["cached_tokens"] for r in ok if r.get("cached_tokens") is not None]
        prompt = [r["prompt_tokens"] for r in ok if r.get("prompt_tokens")]
        out_tok = sum(r.get("completion_tokens") or 0 for r in ok)
        wall = sum(t["trial_wall_s"] for t in ts)
        # Counters only (`*_total`). vLLM also exports a per-request preemption *histogram*
        # (request_num_preemptions_bucket/_count/_sum); summing those by substring inflates
        # the count (seen locally: 0 real preemptions reported as 90 per trial).
        def counter(sub):
            return sum(v for t in ts for m, v in t["metrics_delta"].items()
                       if sub in m and m.endswith("_total"))
        hits = counter("prefix_cache_hits")
        queries = counter("prefix_cache_queries")
        preempt = counter("num_preemptions")

        def peak(sub):  # max over trials of the sampled gauge peak (older runs have none)
            vals = [v for t in ts for m, v in (t.get("gauge_peaks") or {}).items() if sub in m]
            return round(max(vals), 3) if vals else ""
        rows.append({
            "label": k[0], "layout": k[1], "post_tokens": k[2], "concurrency": k[3], "warmup_first": k[4],
            "n_ok": len(ok), "n_err": len(rs) - len(ok), "trials": len(ts),
            "prompt_tokens_mean": round(st.mean(prompt), 1) if prompt else "",
            "shared_prefix_est": round(st.mean(t["shared_prefix_tokens_est"] for t in ts), 1) if ts else "",
            "cached_tokens_mean": round(st.mean(cached), 1) if cached else "",
            "cached_ratio": round(sum(cached) / sum(prompt), 3) if cached and prompt else "",
            "server_hit_rate": round(hits / queries, 3) if queries else "",
            "preemptions": round(preempt, 1),
            "peak_running": peak("num_requests_running"),
            "peak_waiting": peak("num_requests_waiting"),
            "peak_kv_usage": peak("kv_cache_usage") or peak("gpu_cache_usage"),
            "ttft_ms_p50": round(pct(ttft, .5), 1), "ttft_ms_p90": round(pct(ttft, .9), 1),
            "tpot_ms_p50": round(pct(tpot, .5), 2) if tpot else "",
            "trial_wall_s_mean": round(wall / len(ts), 2) if ts else "",
            "req_per_s": round(len(ok) / wall, 2) if wall else "",
            "out_tok_per_s": round(out_tok / wall, 1) if wall else "",
        })
    return rows


def write(rows, out):
    os.makedirs(out, exist_ok=True)
    if not rows:
        print("no rows")
        return
    cols = list(rows[0].keys())
    with open(os.path.join(out, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("| " + " | ".join(cols) + " |\n| " + " | ".join("---" for _ in cols) + " |\n")
        for r in rows:
            f.write("| " + " | ".join(str(r[c]) for c in cols) + " |\n")
    print(open(os.path.join(out, "summary.md"), encoding="utf-8").read())


def plot(rows, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plots")
        return
    pdir = os.path.join(out, "plots")
    os.makedirs(pdir, exist_ok=True)
    for metric, ylabel, fname in [("ttft_ms_p50", "TTFT p50 (ms)", "ttft_vs_post"),
                                  ("trial_wall_s_mean", "time to finish all personas (s)", "wall_vs_post")]:
        for conc in sorted({r["concurrency"] for r in rows}):
            sub = [r for r in rows if r["concurrency"] == conc and r[metric] != ""]
            if not sub:
                continue
            fig, ax = plt.subplots(figsize=(6.4, 4.2))
            for cond in sorted({(r["label"], r["layout"], r["warmup_first"]) for r in sub}):
                pts = sorted((r["post_tokens"], r[metric]) for r in sub
                             if (r["label"], r["layout"], r["warmup_first"]) == cond)
                name = f"{cond[0]} / {cond[1]}" + (" / warmup" if cond[2] else "")
                ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=name)
            ax.set_xlabel("post length (tokens)")
            ax.set_ylabel(ylabel)
            ax.set_title(f"{ylabel}, concurrency={conc}")
            ax.grid(alpha=.3)
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(os.path.join(pdir, f"{fname}_c{conc}.png"), dpi=150)
            plt.close(fig)
    print(f"plots -> {pdir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="results/raw")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    reqs, trials = load(a.raw)
    rows = summarize(reqs, trials)
    write(rows, a.out)
    plot(rows, a.out)


if __name__ == "__main__":
    main()
