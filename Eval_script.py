"""
vLLM benchmark CLIENT using the local eval_dataset (tasks/*.jsonl).

Loads prompts from the eval_dataset directory produced by eval_dataset_builder.py,
sends them to a running vLLM server, collects generation metrics, and optionally
saves a detailed per-task results file for offline evaluation.

Prometheus /metrics endpoint is used to capture speculative-decoding counters
(acceptance length, acceptance rate, per-position rates) before and after the run.

Launch the vLLM server first:
  cd /home/ubuntu/ali_vllm/dflash && python serve_vllm.py

Then run this script:
  cd /home/ubuntu/ali_vllm/dflash && python -m dflash.benchmarkvllm_newdataset \\
      --base-url http://localhost:8013 \\
      --model Qwen/Qwen3-8B \\
      --dataset-dir /home/ubuntu/ali_vllm/check_datset/eval_dataset \\
      --dataset-file tasks_core.jsonl \\
      --concurrency 8 \\
      --max-new-tokens 1024 \\
      --output results.json
"""

import argparse
import json
import os
import random
import re
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import requests
from loguru import logger
from tqdm import tqdm
from transformers import AutoTokenizer


# ---------------------------------------------------------------------------
# Dataset loading from local eval_dataset directory
# ---------------------------------------------------------------------------

DEFAULT_DATASET_DIR = Path("/home/ubuntu/ali_vllm/check_datset/eval_dataset")

SYSTEM_PROMPT = (
    "You are a helpful AI assistant. Complete the task described by the user accurately and thoroughly."
)


def list_dataset_files(dataset_dir: Path) -> list[str]:
    """Return all .jsonl file names in the dataset directory."""
    return sorted(p.name for p in dataset_dir.glob("*.jsonl"))


def load_eval_dataset(
    dataset_dir: Path,
    dataset_file: str,
    category: str | None,
    task_id: str | None,
    num_prompts: int | None,
    seed: int = 42,
) -> list[dict]:
    """
    Load tasks from a JSONL file in the eval_dataset directory.

    Args:
        dataset_dir:  Path to the eval_dataset directory.
        dataset_file: JSONL filename inside dataset_dir (e.g. "tasks.jsonl",
                      "tasks_core.jsonl", "tasks_coding.jsonl", …).
        category:     If given, keep only tasks in this category.
        task_id:      If given, return only the single task with this ID.
        num_prompts:  Max number of tasks to use (randomly sampled after
                      filtering). None means all.
        seed:         RNG seed for reproducible sampling.

    Returns:
        List of task dicts, each with at least: task_id, name, category,
        prompt, expected_behavior, grading_type.
    """
    fpath = dataset_dir / dataset_file
    if not fpath.exists():
        available = list_dataset_files(dataset_dir)
        raise FileNotFoundError(
            f"Dataset file not found: {fpath}\n"
            f"Available files: {available}"
        )

    tasks: list[dict] = []
    with open(fpath) as f:
        for line in f:
            line = line.strip()
            if line:
                tasks.append(json.loads(line))

    if task_id:
        matched = [t for t in tasks if t.get("task_id") == task_id]
        if not matched:
            all_ids = sorted(t.get("task_id", "?") for t in tasks)
            raise ValueError(
                f"task_id '{task_id}' not found in {dataset_file}.\n"
                f"Available IDs:\n" + "\n".join(f"  {i}" for i in all_ids)
            )
        return matched

    if category:
        tasks = [t for t in tasks if t.get("category") == category]
        if not tasks:
            raise ValueError(
                f"No tasks found for category '{category}'. "
                f"Run --list-tasks to see all available task IDs and categories."
            )

    if num_prompts is not None and len(tasks) > num_prompts:
        random.seed(seed)
        tasks = random.sample(tasks, num_prompts)

    return tasks


# ---------------------------------------------------------------------------
# Prometheus /metrics helpers — spec-decode counters
# ---------------------------------------------------------------------------

_NUM_RE = re.compile(r"\}?\s+([0-9eE.+-]+)\s*$")


def _sum_counter(text: str, base_name: str) -> float | None:
    """Sum all label-series for a counter (handles the model_name label)."""
    total = 0.0
    found = False
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        if line.startswith(base_name + "{") or line.split("{")[0] == base_name:
            m = _NUM_RE.search(line)
            if m:
                total += float(m.group(1))
                found = True
    return total if found else None


def _per_pos(text: str, base_name: str) -> dict[int, float]:
    """Return {position_index: count} for a per-position counter."""
    out: dict[int, float] = {}
    for line in text.splitlines():
        if line.startswith("#") or not line.startswith(base_name):
            continue
        pos_m = re.search(r'position="(\d+)"', line)
        val_m = _NUM_RE.search(line)
        if pos_m and val_m:
            i = int(pos_m.group(1))
            out[i] = out.get(i, 0.0) + float(val_m.group(1))
    return out


def get_spec_metrics(base_url: str) -> dict | None:
    try:
        r = requests.get(f"{base_url}/metrics", timeout=10)
        r.raise_for_status()
        t = r.text
    except Exception as e:
        print(f"WARN: could not fetch /metrics: {e}")
        return None
    return {
        "num_drafts":          _sum_counter(t, "vllm:spec_decode_num_drafts_total"),
        "num_draft_tokens":    _sum_counter(t, "vllm:spec_decode_num_draft_tokens_total"),
        "num_accepted_tokens": _sum_counter(t, "vllm:spec_decode_num_accepted_tokens_total"),
        "per_pos":             _per_pos(t, "vllm:spec_decode_num_accepted_tokens_per_pos_total"),
    }


# ---------------------------------------------------------------------------
# Single request (streaming /v1/chat/completions)
# ---------------------------------------------------------------------------

def send_one(
    base_url: str,
    model: str,
    messages: list[dict],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    timeout_s: int,
) -> dict[str, Any]:
    """
    Streaming /v1/chat/completions request.
    Captures TTFT, per-chunk ITL, and output_len.
    """
    payload = {
        "model":       model,
        "messages":    messages,
        "max_tokens":  max_new_tokens,
        "temperature": temperature,
        "top_p":       top_p,
        "stream":      True,
        "stream_options": {"include_usage": True},
    }
    if top_k is not None and top_k > 0:
        payload["top_k"] = top_k

    st = time.perf_counter()
    ttft = 0.0
    most_recent_ts = st
    itls: list[float] = []
    output_len = 0
    text_out: list[str] = []

    with requests.post(
        f"{base_url}/v1/chat/completions",
        json=payload,
        timeout=timeout_s,
        stream=True,
    ) as resp:
        resp.raise_for_status()
        for raw in resp.iter_lines(decode_unicode=True):
            if not raw:
                continue
            line = raw.strip()
            if line.startswith("data:"):
                line = line[5:].lstrip()
            if line == "[DONE]":
                continue
            try:
                data = json.loads(line)
            except Exception:
                continue
            ts = time.perf_counter()
            choices = data.get("choices") or []
            if choices:
                delta = choices[0].get("delta", {})
                content = delta.get("content") or ""
                if content:
                    text_out.append(content)
                    if ttft == 0.0:
                        ttft = ts - st
                    else:
                        itls.append((ts - most_recent_ts) * 1000.0)
                    most_recent_ts = ts
            if data.get("usage"):
                output_len = int(data["usage"].get("completion_tokens", 0))

    e2e = time.perf_counter() - st
    return {
        "text":        "".join(text_out),
        "e2e_latency": e2e,
        "ttft_ms":     ttft * 1000.0,
        "itls":        itls,
        "output_len":  output_len,
    }


def build_messages(task: dict, system_prompt: str) -> list[dict]:
    """Convert a task record to a chat messages list."""
    messages = []
    system = task.get("system_prompt") or system_prompt
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": task["prompt"]})
    return messages


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------

def run_benchmark(args: argparse.Namespace) -> None:
    dataset_dir = Path(args.dataset_dir)

    print(f"Loading eval dataset from : {dataset_dir / args.dataset_file}")
    tasks = load_eval_dataset(
        dataset_dir,
        args.dataset_file,
        args.category,
        args.task_id,
        args.num_prompts,
    )
    print(f"  Loaded {len(tasks)} tasks")

    # Show category breakdown
    cat_counts: dict[str, int] = {}
    for t in tasks:
        c = t.get("category", "unknown")
        cat_counts[c] = cat_counts.get(c, 0) + 1
    print("  Categories:")
    for cat, cnt in sorted(cat_counts.items()):
        print(f"    {cat:30s} {cnt:3d}")

    # Build message lists (no tokenizer needed — using chat completions API)
    task_messages = [(t, build_messages(t, SYSTEM_PROMPT)) for t in tasks]

    # Flush prefix cache (best-effort)
    try:
        requests.post(f"{args.base_url}/reset_prefix_cache", timeout=30)
    except Exception:
        pass

    bs = max(args.concurrency, 1)

    def _send(task_msgs: tuple[dict, list[dict]]) -> dict[str, Any]:
        task, msgs = task_msgs
        result = send_one(
            args.base_url, args.model, msgs,
            args.max_new_tokens, args.temperature,
            args.top_p, args.top_k, args.timeout_s,
        )
        result["task_id"]          = task["task_id"]
        result["task_name"]        = task.get("name", "")
        result["category"]         = task.get("category", "")
        result["grading_type"]     = task.get("grading_type", "")
        result["expected_behavior"] = task.get("expected_behavior", "")
        result["prompt_len"]       = len(task["prompt"])
        return result

    # ── Warmup ───────────────────────────────────────────────────────────────
    warmup_n = min(bs, len(task_messages))
    if warmup_n > 0:
        print(f"\nWarming up with {warmup_n} request(s)...")
        with ThreadPoolExecutor(max_workers=warmup_n) as pool:
            list(pool.map(_send, task_messages[:warmup_n]))
        bench_items = task_messages[warmup_n:]
    else:
        bench_items = task_messages

    if not bench_items:
        print("No prompts remaining after warmup — increase --num-prompts.")
        return

    # ── Snapshot acceptance counters AFTER warmup ────────────────────────────
    m_before = get_spec_metrics(args.base_url)
    if m_before and m_before["num_drafts"] is not None:
        print(f"Spec metrics BEFORE: drafts={m_before['num_drafts']:.0f}  "
              f"accepted={m_before['num_accepted_tokens']:.0f}")

    # ── Benchmark ─────────────────────────────────────────────────────────────
    print(f"\nBenchmarking {len(bench_items)} tasks, concurrency={args.concurrency}...")
    start = time.perf_counter()
    total_tokens = 0
    e2e_latencies: list[float] = []
    all_itls: list[float] = []
    all_ttfts: list[float] = []
    per_task_results: list[dict] = []

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {pool.submit(_send, item): item for item in bench_items}
        for fut in tqdm(as_completed(futures), total=len(bench_items)):
            out = fut.result()
            total_tokens += out["output_len"]
            e2e_latencies.append(out["e2e_latency"])
            all_itls.extend(out["itls"])
            if out["ttft_ms"] > 0:
                all_ttfts.append(out["ttft_ms"])
            per_task_results.append(out)

    elapsed = time.perf_counter() - start
    m_after = get_spec_metrics(args.base_url)

    # ── Acceptance length from counter delta ──────────────────────────────────
    accept_length = float("nan")
    accept_rate   = float("nan")
    d_drafts = d_acc = d_draft_tok = 0.0
    if m_before and m_after and m_after["num_drafts"] is not None:
        d_drafts    = m_after["num_drafts"]          - m_before["num_drafts"]
        d_acc       = m_after["num_accepted_tokens"] - m_before["num_accepted_tokens"]
        if m_after["num_draft_tokens"] is not None:
            d_draft_tok = m_after["num_draft_tokens"] - m_before["num_draft_tokens"]
        if d_drafts > 0:
            accept_length = 1.0 + d_acc / d_drafts
        if d_draft_tok > 0:
            accept_rate = d_acc / d_draft_tok

    # ── Print results ─────────────────────────────────────────────────────────
    print()
    print("=" * 65)
    print(f"  Dataset file       : {args.dataset_file}")
    print(f"  Category filter    : {args.category or '(all)'}")
    print(f"  Tasks benchmarked  : {len(per_task_results)}")
    print(f"  Concurrency        : {args.concurrency}")
    print(f"  Total wall time    : {elapsed:.2f}s")
    print(f"  Output tokens      : {total_tokens:,}")
    print()
    print(f"  Throughput         : {total_tokens / elapsed:,.1f} tok/s")
    print(f"  Accept length      : {accept_length:.3f}  (mean, incl. bonus token)")
    print(f"  Accept rate        : {100 * accept_rate:.2f}%")
    print()
    print(f"  Spec-decode counters (delta over benchmark):")
    print(f"    num_drafts           : {int(d_drafts)}")
    print(f"    num_draft_tokens     : {int(d_draft_tok)}")
    print(f"    num_accepted_tokens  : {int(d_acc)}")
    if e2e_latencies:
        print()
        print(f"  E2E latency (s)")
        print(f"    mean : {statistics.mean(e2e_latencies):.3f}")
        print(f"    p50  : {float(np.percentile(e2e_latencies, 50)):.3f}")
        print(f"    p95  : {float(np.percentile(e2e_latencies, 95)):.3f}")
    if all_ttfts:
        print(f"  TTFT (ms)  mean : {statistics.mean(all_ttfts):.2f}")
    if all_itls:
        print(f"  ITL  (ms)  mean : {statistics.mean(all_itls):.2f}  "
              f"median : {statistics.median(all_itls):.2f}")

    if (m_before and m_after and m_after.get("per_pos")
            and m_before.get("per_pos") and d_drafts > 0):
        print()
        print("  Per-position accept rate:")
        for i in sorted(m_after["per_pos"]):
            c = m_after["per_pos"].get(i, 0) - m_before["per_pos"].get(i, 0)
            print(f"    pos {i}: {100 * c / d_drafts:.2f}%")

    if m_after and m_after["num_drafts"] in (None, 0):
        print()
        print("  NOTE: no spec-decode counters in /metrics.")
        print("        Server may not be running V1 engine or DFlash is not active.")

    print("=" * 65)

    # ── Per-category throughput breakdown ────────────────────────────────────
    if len(cat_counts) > 1:
        print()
        print("  Per-category summary:")
        cat_tokens: dict[str, int] = {}
        cat_latencies: dict[str, list[float]] = {}
        for r in per_task_results:
            c = r.get("category", "unknown")
            cat_tokens[c] = cat_tokens.get(c, 0) + r["output_len"]
            cat_latencies.setdefault(c, []).append(r["e2e_latency"])
        print(f"  {'Category':30s} {'Tasks':>5}  {'Tokens':>8}  {'AvgLat(s)':>9}")
        for c in sorted(cat_latencies):
            avg = statistics.mean(cat_latencies[c])
            print(f"  {c:30s} {len(cat_latencies[c]):5d}  "
                  f"{cat_tokens.get(c, 0):8d}  {avg:9.3f}")

    # ── Save detailed results ─────────────────────────────────────────────────
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        summary = {
            "dataset_file":    args.dataset_file,
            "category_filter": args.category,
            "num_tasks":       len(per_task_results),
            "concurrency":     args.concurrency,
            "wall_time_s":     elapsed,
            "total_tokens":    total_tokens,
            "throughput_tok_s": total_tokens / elapsed,
            "accept_length":   accept_length,
            "accept_rate":     accept_rate,
            "e2e_latency_mean_s": statistics.mean(e2e_latencies) if e2e_latencies else None,
            "e2e_latency_p50_s":  float(np.percentile(e2e_latencies, 50)) if e2e_latencies else None,
            "e2e_latency_p95_s":  float(np.percentile(e2e_latencies, 95)) if e2e_latencies else None,
            "ttft_mean_ms":    statistics.mean(all_ttfts) if all_ttfts else None,
            "itl_mean_ms":     statistics.mean(all_itls) if all_itls else None,
        }
        output_data = {"summary": summary, "tasks": per_task_results}
        with open(out_path, "w") as f:
            json.dump(output_data, f, indent=2)
        print(f"\n  Detailed results saved to: {out_path}")
        print("  Each task entry has: task_id, category, grading_type,")
        print("  text (model output), expected_behavior, e2e_latency, output_len, ...")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="vLLM benchmark using local eval_dataset tasks",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--base-url", default="http://localhost:8013",
        help="vLLM server base URL",
    )
    parser.add_argument(
        "--model", default=None,
        help="Model name (must match the served model)",
    )
    parser.add_argument(
        "--dataset-dir", default=str(DEFAULT_DATASET_DIR),
        help="Path to the eval_dataset directory",
    )
    parser.add_argument(
        "--dataset-file", default="tasks_core.jsonl",
        help=(
            "JSONL file inside --dataset-dir to load. "
            "Options: tasks.jsonl, tasks_core.jsonl, tasks_coding.jsonl, "
            "tasks_writing.jsonl, tasks_csv_analysis.jsonl, "
            "tasks_meeting_analysis.jsonl, tasks_log_analysis.jsonl, "
            "tasks_research.jsonl, tasks_analysis.jsonl, tasks_skills.jsonl, "
            "tasks_productivity.jsonl, tasks_integrations.jsonl, tasks_memory.jsonl"
        ),
    )
    parser.add_argument(
        "--category", default=None,
        help="Filter to a single category (e.g. 'coding', 'writing', 'analysis')",
    )
    parser.add_argument(
        "--task-id", default=None,
        help="Run a single specific task by its task_id (e.g. 'task_blog', 'task_weather')",
    )
    parser.add_argument(
        "--num-prompts", type=int, default=None,
        help="Max tasks to benchmark (random sample). Default: all tasks in file.",
    )
    parser.add_argument("--concurrency",    type=int,   default=4)
    parser.add_argument("--max-new-tokens", type=int,   default=1024)
    parser.add_argument("--temperature",    type=float, default=0.0)
    parser.add_argument("--top-p",          type=float, default=1.0)
    parser.add_argument("--top-k",          type=int,   default=1)
    parser.add_argument("--timeout-s",      type=int,   default=3600)
    parser.add_argument(
        "--output", type=str, default=None,
        help="Optional path to save per-task results as JSON (e.g. results.json)",
    )
    parser.add_argument(
        "--list-files", action="store_true",
        help="List available dataset files in --dataset-dir and exit",
    )
    parser.add_argument(
        "--list-tasks", action="store_true",
        help="List all task IDs (and categories) in --dataset-file and exit",
    )

    args = parser.parse_args()

    if args.list_files:
        files = list_dataset_files(Path(args.dataset_dir))
        print(f"Available dataset files in {args.dataset_dir}:")
        for f in files:
            print(f"  {f}")
        return

    if args.list_tasks:
        fpath = Path(args.dataset_dir) / args.dataset_file
        tasks: list[dict] = []
        with open(fpath) as f:
            for line in f:
                line = line.strip()
                if line:
                    tasks.append(json.loads(line))
        print(f"Tasks in {args.dataset_file}  ({len(tasks)} total):\n")
        print(f"  {'task_id':40s} {'category':25s} {'grading_type'}")
        print("  " + "-" * 80)
        for t in tasks:
            print(f"  {t.get('task_id','?'):40s} {t.get('category','?'):25s} {t.get('grading_type','?')}")
        return

    if not args.model:
        parser.error("--model is required for benchmarking")

    # ── Interactive task picker — only for tasks.jsonl (the full dataset) ──────
    # Category-specific files (e.g. tasks_csv_analysis.jsonl) run directly.
    is_full_dataset = args.dataset_file in ("tasks.jsonl", "tasks_core.jsonl")
    if is_full_dataset and not args.task_id and not args.category and not args.num_prompts:
        fpath = Path(args.dataset_dir) / args.dataset_file
        all_tasks: list[dict] = []
        with open(fpath) as f:
            for line in f:
                line = line.strip()
                if line:
                    all_tasks.append(json.loads(line))

        print(f"\nTasks in {args.dataset_file}  ({len(all_tasks)} total):\n")
        print(f"  {'#':>4}  {'task_id':40s} {'category':25s} {'grading_type'}")
        print("  " + "-" * 85)
        for idx, t in enumerate(all_tasks):
            print(f"  {idx+1:>4}  {t.get('task_id','?'):40s} "
                  f"{t.get('category','?'):25s} {t.get('grading_type','?')}")

        print("\nEnter a task number, task_id, or press Enter to run ALL: ", end="", flush=True)
        choice = input().strip()

        if choice == "":
            pass  # run all
        elif choice.isdigit():
            idx = int(choice) - 1
            if 0 <= idx < len(all_tasks):
                args.task_id = all_tasks[idx]["task_id"]
                print(f"Selected: {args.task_id}")
            else:
                print(f"Invalid number. Must be between 1 and {len(all_tasks)}.")
                return
        else:
            args.task_id = choice

    run_benchmark(args)


if __name__ == "__main__":
    main()
#    --base-url http://localhost:8013 \--model Qwen/Qwen3-8B \--dataset-file tasks_csv_analysis.jsonl \--output result.json

'''
 python -m dflash.benchmarkvllm_newdataset \
    --base-url http://localhost:8013 \
    --model Qwen/Qwen3-8B \
    --dataset-file  tasks.jsonl \
    --output result.json
'''
