"""
Latency vs. throughput by batch size in vLLM 0.8.5 (V1 engine, single GPU, offline).

Every request has the same length, so all requests of a batch finish together:
the time of one batch is the latency of each request in it.

Saves results/batch_tradeoff.json and results/batch_tradeoff.xlsx (one sheet per metric).
"""
import json
import math
import os
import random
import statistics
import time
from pathlib import Path

# Must be set before importing vllm
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # engine in this process, so the KV size can be read
os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")

from openpyxl import Workbook
from openpyxl.styles import Font
from vllm import LLM, SamplingParams

MODEL = "/data1/kdh/huggingface/Qwen3-4B"
BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
INPUT_LEN = 1024  # tokens per request
OUTPUT_LEN = 128
REPEATS = 5  # measured runs per batch size, after one warm-up run
RESULT_DIR = Path(__file__).resolve().parent / "results"


def save_xlsx(path, sheets):
    """Save tables to one Excel file, one sheet per table.

    sheets: sheet name -> (header, rows). Use numbers (not formatted text) in the rows.
    """
    workbook = Workbook()
    workbook.remove(workbook.active)  # drop the empty default sheet
    for sheet_name, (header, rows) in sheets.items():
        sheet = workbook.create_sheet(sheet_name)
        sheet.append(list(header))
        for cell in sheet[1]:
            cell.font = Font(bold=True)
        for row in rows:
            sheet.append(list(row))

        # Column width: long enough for the longest value
        for column in sheet.columns:
            width = 0
            for cell in column:
                width = max(width, len(str(cell.value)))
            sheet.column_dimensions[column[0].column_letter].width = width + 2

    workbook.save(path)
    print(f"Saved: {path}")


def timed_generate(llm, prompts, max_tokens):
    params = SamplingParams(temperature=0, max_tokens=max_tokens, ignore_eos=True)
    start = time.perf_counter()
    llm.generate(prompts, params, use_tqdm=False)
    return time.perf_counter() - start


def measure(llm, batch):
    prompts = [{"prompt_token_ids": [random.randrange(1000, 100000) for _ in range(INPUT_LEN)]}
               for _ in range(batch)]
    timed_generate(llm, prompts, OUTPUT_LEN)  # warm-up
    total = statistics.median(timed_generate(llm, prompts, OUTPUT_LEN) for _ in range(REPEATS))
    # Only the prompt and the first output token: an estimate of the prefill part
    prefill = statistics.median(timed_generate(llm, prompts, 1) for _ in range(REPEATS))
    return {
        "batch": batch,
        "latency_s": total,
        "prefill_s": prefill,
        "ms_per_output_token": (total - prefill) / (OUTPUT_LEN - 1) * 1000,
        "output_tokens_per_s": batch * OUTPUT_LEN / total,
        "all_tokens_per_s": batch * (INPUT_LEN + OUTPUT_LEN) / total,
    }


def main():
    random.seed(0)
    # Prefix caching off: the same prompts are sent again in every run
    llm = LLM(MODEL, max_model_len=4096, gpu_memory_utilization=0.9, enable_prefix_caching=False)
    kv_blocks = llm.llm_engine.engine_core.engine_core.scheduler.kv_cache_manager.num_gpu_blocks
    block_size = llm.llm_engine.cache_config.block_size
    max_requests = kv_blocks // math.ceil((INPUT_LEN + OUTPUT_LEN) / block_size)

    rows = [measure(llm, batch) for batch in BATCH_SIZES]
    RESULT_DIR.mkdir(exist_ok=True)
    json_path = RESULT_DIR / "batch_tradeoff.json"
    json_path.write_text(json.dumps({"input_len": INPUT_LEN, "output_len": OUTPUT_LEN,
                                     "max_requests_in_kv": max_requests, "rows": rows}, indent=2))

    print(f"\n{INPUT_LEN} input + {OUTPUT_LEN} output tokens per request. Median of {REPEATS} runs")
    print(f"KV cache: {kv_blocks * block_size:,} tokens = {max_requests} requests at once\n")
    header = ("Batch", "Latency (s)", "Prefill (s)", "ms / output token", "Output tokens/s",
              "All tokens/s", "Fits in KV")
    print("".join(f"{name:>18}" for name in header))
    for r in rows:
        values = (r["batch"], f"{r['latency_s']:.2f}", f"{r['prefill_s']:.2f}",
                  f"{r['ms_per_output_token']:.1f}", f"{r['output_tokens_per_s']:,.0f}",
                  f"{r['all_tokens_per_s']:,.0f}", "yes" if r["batch"] <= max_requests else "no")
        print("".join(f"{value:>18}" for value in values))
    print(f"\nSaved: {json_path}")

    # Excel file: one sheet per metric, one row per batch size
    metric_sheets = [  # (sheet name, key in a row, column name)
        ("Latency", "latency_s", "Latency (s)"),
        ("Prefill", "prefill_s", "Prefill (s)"),
        ("ms per output token", "ms_per_output_token", "ms / output token"),
        ("Output throughput", "output_tokens_per_s", "Output tokens/s"),
        ("All-token throughput", "all_tokens_per_s", "All tokens/s"),
    ]
    sheets = {}

    summary_rows = []
    tradeoff_rows = []
    for r in rows:
        fits = "yes" if r["batch"] <= max_requests else "no"
        summary_rows.append((r["batch"], round(r["latency_s"], 4), round(r["prefill_s"], 4),
                             round(r["ms_per_output_token"], 2), round(r["output_tokens_per_s"], 2),
                             round(r["all_tokens_per_s"], 2), fits))
        tradeoff_rows.append((r["batch"], round(r["latency_s"], 4), round(r["output_tokens_per_s"], 2)))
    sheets["Summary"] = (header, summary_rows)
    sheets["Tradeoff"] = (("Batch", "Latency (s)", "Output tokens/s"), tradeoff_rows)

    for sheet_name, key, column_name in metric_sheets:
        sheet_rows = []
        for r in rows:
            sheet_rows.append((r["batch"], round(r[key], 4)))
        sheets[sheet_name] = (("Batch", column_name), sheet_rows)

    sheets["Settings"] = (("Setting", "Value"), [
        ("Model", MODEL),
        ("Input tokens per request", INPUT_LEN),
        ("Output tokens per request", OUTPUT_LEN),
        ("Measured runs per batch size (median)", REPEATS),
        ("Requests that fit in the KV cache at once", max_requests),
    ])
    save_xlsx(RESULT_DIR / "batch_tradeoff.xlsx", sheets)


if __name__ == "__main__":
    main()
