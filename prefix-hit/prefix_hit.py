"""
KV cache memory and computation saved by a prefix hit in vLLM 0.8.5 (V1 engine, single GPU, offline).

The tables are printed and saved to results/prefix_hit.xlsx, one sheet per metric.
"""
import os

# Must be set before importing vllm
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # engine in this process, so its internals can be read
os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")  # hide vLLM INFO logs

import random
import statistics
import time
from collections import Counter
from pathlib import Path

import torch
from openpyxl import Workbook
from openpyxl.styles import Font
from vllm import LLM, SamplingParams

MODEL = "/data1/kdh/huggingface/Qwen3-4B"
NUM_REQUESTS = 8
INPUT_LEN = 1024  # tokens per request
# How many leading TOKENS (not blocks) are the same in all requests. Multiples of 16 (= one block).
# The first value (0) is the baseline.
SAME_PREFIX_TOKENS = [0, 256, 512, 768, 1008]
REPEATS = 5  # measured runs per case, after one warm-up run
RESULT_PATH = Path(__file__).resolve().parent / "results" / "prefix_hit.xlsx"

steps = []  # (computed tokens, seconds, block IDs held by the requests)


def format_size(num_bytes):
    """Format as GB (10^9 bytes) or MB (10^6 bytes)."""
    if abs(num_bytes) >= 1e9:
        return f"{num_bytes / 1e9:,.2f} GB"
    return f"{num_bytes / 1e6:,.1f} MB"


def unique_bytes(tensors):
    """Bytes the tensors occupy on the GPU. Tensors sharing the same memory are counted once."""
    size_by_address = {}
    for tensor in tensors:
        if tensor.is_cuda:
            storage = tensor.untyped_storage()
            size_by_address[storage.data_ptr()] = storage.nbytes()
    return sum(size_by_address.values())


def print_table(header, rows):
    """Print rows under a header. The first column is right-aligned, the others left-aligned."""
    table = [list(header)]
    for row in rows:
        cells = []
        for cell in row:
            cells.append(str(cell))
        table.append(cells)

    widths = []
    for col in range(len(header)):
        width = 0
        for cells in table:
            width = max(width, len(cells[col]))
        widths.append(width)

    table.insert(1, ["-" * width for width in widths])
    for cells in table:
        line = cells[0].rjust(widths[0])
        for col in range(1, len(cells)):
            line += "  " + cells[col].ljust(widths[col])
        print(line)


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

    path.parent.mkdir(exist_ok=True)
    workbook.save(path)
    print(f"\nSaved: {path}")


def record_steps(runner, kv_manager):
    """Wrap execute_model to record every step, without modifying vLLM code."""
    original = runner.execute_model

    def execute_model(scheduler_output, *args, **kwargs):
        # The scheduler has already allocated the blocks of this step, so they can be listed here.
        # A block shared by several requests appears once for each of them.
        block_ids = [b.block_id for blocks in kv_manager.req_to_blocks.values() for b in blocks]
        torch.cuda.synchronize()
        start = time.perf_counter()
        output = original(scheduler_output, *args, **kwargs)
        torch.cuda.synchronize()
        steps.append((scheduler_output.total_num_scheduled_tokens, time.perf_counter() - start, block_ids))
        return output

    runner.execute_model = execute_model


def random_tokens(n):
    return [random.randrange(1000, 100000) for _ in range(n)]


def run_once(llm, prefix_tokens):
    """Send NUM_REQUESTS requests whose first prefix_tokens tokens are the same and already cached."""
    params = SamplingParams(max_tokens=1, ignore_eos=True)  # max_tokens=1: prefill only
    llm.llm_engine.reset_prefix_cache()
    prefix = random_tokens(prefix_tokens)
    if prefix:
        llm.generate([{"prompt_token_ids": prefix}], params, use_tqdm=False)  # fill the cache

    prompts = [{"prompt_token_ids": prefix + random_tokens(INPUT_LEN - prefix_tokens)}
               for _ in range(NUM_REQUESTS)]
    steps.clear()  # do not count the cache-filling request
    llm.generate(prompts, params, use_tqdm=False)
    tokens, seconds, block_ids = zip(*steps)
    return sum(tokens), sum(seconds), max(block_ids, key=len)  # block IDs of the step holding the most


def count_blocks(block_ids):
    """(shared, own): blocks used by two or more requests, and blocks used by only one request."""
    users = Counter(block_ids)  # block ID -> number of requests using it
    shared = sum(1 for count in users.values() if count > 1)
    return shared, len(users) - shared


def estimate_flops(runner, computed_tokens):
    """Estimated (linear, attention) FLOPs of the prefill. Matrix multiplications only, without lm_head."""
    # Linear layers: every computed token is multiplied by every 2D weight of the decoder layers
    linear_weights = sum(p.numel() for name, p in runner.model.named_parameters()
                         if ".layers." in name and p.ndim == 2)
    linear = 2 * linear_weights * computed_tokens

    # Attention: every computed token attends to itself and all earlier tokens, cached or not
    cached_len = INPUT_LEN - computed_tokens // NUM_REQUESTS
    pairs = NUM_REQUESTS * (INPUT_LEN * (INPUT_LEN + 1) - cached_len * (cached_len + 1)) // 2
    # Per pair, query head and layer: head_size multiply-adds for QK^T and head_size for the sum of V
    macs_per_pair = 2 * runner.num_attn_layers * runner.num_query_heads * runner.head_size
    attention = 2 * pairs * macs_per_pair
    return linear, attention


def saved(value, baseline):
    return f"{1 - value / baseline:.1%}"


def main():
    random.seed(0)
    # enforce_eager: run every case the same way (no CUDA graph for the small batches only)
    llm = LLM(MODEL, max_model_len=4096, enforce_eager=True, use_tqdm_on_load=False)
    engine_core = llm.llm_engine.engine_core.engine_core
    runner = engine_core.model_executor.driver_worker.worker.model_runner
    kv_manager = engine_core.scheduler.kv_cache_manager
    record_steps(runner, kv_manager)
    block_bytes = unique_bytes(runner.kv_caches) // kv_manager.num_gpu_blocks

    memory_rows, compute_rows = [], []
    cases = []  # the same numbers as numbers (not text), for the Excel file
    baseline = None
    for prefix_tokens in SAME_PREFIX_TOKENS:
        results = [run_once(llm, prefix_tokens) for _ in range(REPEATS + 1)][1:]  # drop the warm-up run
        tokens, _, block_ids = results[-1]
        seconds = statistics.median(r[1] for r in results)
        linear, attention = estimate_flops(runner, tokens)
        if baseline is None:
            baseline = (tokens, linear + attention, seconds, len(block_ids))

        shared, own = count_blocks(block_ids)
        used = shared + own
        memory_rows.append((prefix_tokens, shared, own, used, format_size(used * block_bytes),
                            format_size((len(block_ids) - used) * block_bytes)))
        compute_rows.append((prefix_tokens, f"{tokens:,}", f"{linear / 1e12:.2f}", f"{attention / 1e12:.2f}",
                             f"{seconds * 1000:.1f}", saved(tokens, baseline[0]),
                             saved(linear + attention, baseline[1]), saved(seconds, baseline[2])))
        cases.append({
            "prefix": prefix_tokens,
            "shared_blocks": shared,
            "own_blocks": own,
            "used_blocks": used,
            "memory_used_mb": used * block_bytes / 1e6,
            "memory_saved_mb": (len(block_ids) - used) * block_bytes / 1e6,
            "memory_saved_pct": (1 - used / baseline[3]) * 100,
            "tokens": tokens,
            "tokens_saved_pct": (1 - tokens / baseline[0]) * 100,
            "linear_tflop": linear / 1e12,
            "attention_tflop": attention / 1e12,
            "flop_saved_pct": (1 - (linear + attention) / baseline[1]) * 100,
            "time_ms": seconds * 1000,
            "time_saved_pct": (1 - seconds / baseline[2]) * 100,
        })

    print(f"\n{NUM_REQUESTS} requests x {INPUT_LEN} tokens."
          f" One KV block = {runner.block_size} tokens = {format_size(block_bytes)}")
    print("\n== KV cache memory while the requests are running ==")
    print(f"If nothing is shared: {baseline[3]} blocks = {format_size(baseline[3] * block_bytes)}")
    print_table(("Same prefix (tokens)", "Shared blocks (stored once)", "Own blocks (all requests)",
                 "Used blocks (shared + own)", "Memory used", "Memory saved"), memory_rows)
    print(f"\n== Prefill computation (time: median of {REPEATS} runs) ==")
    print_table(("Same prefix (tokens)", "Computed tokens (all requests)", "Linear TFLOP (est.)",
                 "Attention TFLOP (est.)", "Model time (ms)", "Tokens saved", "FLOP saved", "Time saved"),
                compute_rows)

    # Excel file, one sheet per metric. Each row is one "same prefix" case.
    block_rows = []
    memory_sheet_rows = []
    token_rows = []
    flop_rows = []
    time_rows = []
    for case in cases:
        block_rows.append((case["prefix"], case["shared_blocks"], case["own_blocks"], case["used_blocks"]))
        memory_sheet_rows.append((case["prefix"], round(case["memory_used_mb"], 1),
                                  round(case["memory_saved_mb"], 1), round(case["memory_saved_pct"], 1)))
        token_rows.append((case["prefix"], case["tokens"], round(case["tokens_saved_pct"], 1)))
        flop_rows.append((case["prefix"], round(case["linear_tflop"], 3), round(case["attention_tflop"], 3),
                          round(case["linear_tflop"] + case["attention_tflop"], 3),
                          round(case["flop_saved_pct"], 1)))
        time_rows.append((case["prefix"], round(case["time_ms"], 2), round(case["time_saved_pct"], 1)))

    settings_rows = [
        ("Model", MODEL),
        ("Requests", NUM_REQUESTS),
        ("Input tokens per request", INPUT_LEN),
        ("Measured runs per case (median)", REPEATS),
        ("Tokens per KV block", runner.block_size),
        ("One KV block (MB)", round(block_bytes / 1e6, 3)),
        ("Blocks if nothing is shared", baseline[3]),
    ]
    sheets = {
        "KV blocks": (("Same prefix (tokens)", "Shared blocks (stored once)", "Own blocks (all requests)",
                       "Used blocks (shared + own)"), block_rows),
        "KV memory": (("Same prefix (tokens)", "Memory used (MB)", "Memory saved (MB)", "Memory saved (%)"),
                      memory_sheet_rows),
        "Computed tokens": (("Same prefix (tokens)", "Computed tokens (all requests)", "Tokens saved (%)"),
                            token_rows),
        "FLOP": (("Same prefix (tokens)", "Linear TFLOP (est.)", "Attention TFLOP (est.)", "Total TFLOP (est.)",
                  "FLOP saved (%)"), flop_rows),
        "Model time": (("Same prefix (tokens)", f"Model time (ms, median of {REPEATS})", "Time saved (%)"),
                       time_rows),
        "Settings": (("Setting", "Value"), settings_rows),
    }
    save_xlsx(RESULT_PATH, sheets)


if __name__ == "__main__":
    main()
