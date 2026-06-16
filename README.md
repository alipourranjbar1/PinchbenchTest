# Eval PinchBench

A vLLM benchmark client for the [PinchBench](https://github.com/pinchbench) evaluation dataset. Loads task prompts from local JSONL files, sends them to a running vLLM server via the OpenAI-compatible chat completions API, and reports throughput, latency, and speculative-decoding metrics.

## Overview

This repo contains:

- **`Eval_script.py`** — benchmark runner that drives a vLLM server with PinchBench tasks
- **`eval_dataset/`** — 147 real-world agent tasks exported from PinchBench, split by category

The benchmark measures **inference performance** (tokens/s, TTFT, ITL, acceptance length/rate). It does **not** run PinchBench grading (automated checks, LLM judge, etc.); task outputs are saved for offline evaluation.

## Directory Structure

```
Eval_pinchbench/
├── Eval_script.py          # Benchmark client
├── README.md
└── eval_dataset/
    ├── stats.json          # Dataset statistics
    ├── tasks.jsonl         # Full dataset (147 tasks)
    ├── tasks_core.jsonl    # Core subset (21 tasks)
    ├── tasks_coding.jsonl
    ├── tasks_writing.jsonl
    ├── tasks_analysis.jsonl
    ├── tasks_csv_analysis.jsonl
    ├── tasks_log_analysis.jsonl
    ├── tasks_meeting_analysis.jsonl
    ├── tasks_research.jsonl
    ├── tasks_research_not.jsonl
    ├── tasks_skills.jsonl
    ├── tasks_productivity.jsonl
    ├── tasks_integrations.jsonl
    └── tasks_memory.jsonl
```

## Dataset

| File | Tasks | Categories |
|------|------:|------------|
| `tasks.jsonl` | 147 | All |
| `tasks_core.jsonl` | 21 | Mixed core subset |
| `tasks_coding.jsonl` | 14 | coding |
| `tasks_writing.jsonl` | 6 | writing |
| `tasks_analysis.jsonl` | 12 | analysis |
| `tasks_csv_analysis.jsonl` | 26 | csv_analysis |
| `tasks_log_analysis.jsonl` | 30 | log_analysis |
| `tasks_meeting_analysis.jsonl` | 28 | meeting_analysis |
| `tasks_research.jsonl` | 12 | research |
| `tasks_research_not.jsonl` | 12 | research (no-tools variant) |
| `tasks_skills.jsonl` | 6 | skills |
| `tasks_productivity.jsonl` | 8 | productivity |
| `tasks_integrations.jsonl` | 3 | integrations |
| `tasks_memory.jsonl` | 2 | memory |

### Grading types

| Type | Count |
|------|------:|
| hybrid | 101 |
| automated | 25 |
| llm_judge | 21 |

Each task record includes: `task_id`, `name`, `category`, `prompt`, `expected_behavior`, `grading_type`, `grading_criteria`, and optional `automated_code`, `rubric_criteria`, and `workspace_files`.

## Prerequisites

```bash
pip install requests loguru tqdm numpy transformers
```

You also need a vLLM server running with the OpenAI-compatible API. Example (with DFlash speculative decoding):

```bash
# From your vLLM / DFlash setup
vllm serve Qwen/Qwen3-8B \
  --speculative-config '{"method":"dflash","model":"z-lab/Qwen3-8B-DFlash-b16","num_speculative_tokens":8}' \
  --max-num-batched-tokens 32768 \
  --max-num-seqs 16 \
  --attention-backend flash_attn \
  --port 8013
```

## Quick Start

```bash
cd Eval_pinchbench

# List available dataset files
python Eval_script.py --list-files

# List tasks in a dataset file
python Eval_script.py --list-tasks --dataset-file tasks_core.jsonl

# Run benchmark on analysis tasks
python Eval_script.py \
  --base-url http://localhost:8013 \
  --model Qwen/Qwen3-8B \
  --dataset-dir ./eval_dataset \
  --dataset-file tasks_analysis.jsonl \
  --concurrency 1 \
  --max-new-tokens 1024 \
  --output results/results_analysis.json
```

> **Note:** Pass `--dataset-dir ./eval_dataset` when running from this directory. The script default points to a legacy path on the original machine.

## CLI Reference

| Flag | Default | Description |
|------|---------|-------------|
| `--base-url` | `http://localhost:8013` | vLLM server base URL |
| `--model` | *(required)* | Model name served by vLLM |
| `--dataset-dir` | *(see note above)* | Path to `eval_dataset/` |
| `--dataset-file` | `tasks_core.jsonl` | JSONL file to load |
| `--category` | — | Filter to one category (e.g. `coding`) |
| `--task-id` | — | Run a single task by ID |
| `--num-prompts` | all | Random sample size |
| `--concurrency` | 4 | Parallel requests |
| `--max-new-tokens` | 1024 | Max completion tokens |
| `--temperature` | 0.0 | Sampling temperature |
| `--top-p` | 1.0 | Top-p sampling |
| `--top-k` | 1 | Top-k sampling |
| `--timeout-s` | 3600 | Per-request timeout (seconds) |
| `--output` | — | Save detailed JSON results |
| `--list-files` | — | List dataset files and exit |
| `--list-tasks` | — | List task IDs in a file and exit |

When using `tasks.jsonl` or `tasks_core.jsonl` without filters, the script shows an interactive task picker.

## Metrics

The benchmark reports:

- **Throughput** — output tokens per second
- **E2E latency** — mean, p50, p95 (seconds)
- **TTFT** — time to first token (ms)
- **ITL** — inter-token latency (ms)
- **Accept length** — mean accepted tokens per draft (from Prometheus counters)
- **Accept rate** — fraction of draft tokens accepted
- **Per-position accept rate** — acceptance by draft position

Speculative-decoding counters are read from the vLLM `/metrics` endpoint (`vllm:spec_decode_*`). If counters are missing, the server may not have speculative decoding enabled.

## Output Format

When `--output` is set, results are saved as JSON:

```json
{
  "summary": {
    "dataset_file": "tasks_analysis.jsonl",
    "num_tasks": 12,
    "throughput_tok_s": 142.3,
    "accept_length": 3.21,
    "accept_rate": 0.87,
    "e2e_latency_mean_s": 4.12,
    "ttft_mean_ms": 89.4,
    "itl_mean_ms": 12.1
  },
  "tasks": [
    {
      "task_id": "task_openclaw_comprehension",
      "category": "analysis",
      "text": "...",
      "e2e_latency": 5.2,
      "output_len": 512,
      "expected_behavior": "..."
    }
  ]
}
```

## Example Runs

```bash
# Core subset, high concurrency
python Eval_script.py \
  --base-url http://localhost:8013 \
  --model Qwen/Qwen3-8B \
  --dataset-dir ./eval_dataset \
  --dataset-file tasks_core.jsonl \
  --concurrency 8 \
  --output results/results_core.json

# Single task
python Eval_script.py \
  --base-url http://localhost:8013 \
  --model Qwen/Qwen3-8B \
  --dataset-dir ./eval_dataset \
  --dataset-file tasks_coding.jsonl \
  --task-id task_git_rescue_recovery \
  --output results/task_git_rescue.json

# Category filter within full dataset
python Eval_script.py \
  --base-url http://localhost:8013 \
  --model Qwen/Qwen3-8B \
  --dataset-dir ./eval_dataset \
  --dataset-file tasks.jsonl \
  --category coding \
  --num-prompts 5
```

## Related Projects

- **PinchBench** — full agent benchmark with grading, workspace isolation, and tool use (`evaluator/skill/` in the parent repo)
- **DFlash / vLLM** — speculative decoding stack used for accelerated inference benchmarking

## License

See the parent repository for license information.
