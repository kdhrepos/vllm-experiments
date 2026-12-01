"""
Enough memory vs. recompute vs. swap vs. LMCache in vLLM 0.8.5 (V0 engine, single GPU, offline).

Workload: NUM_DOCS long documents and NUM_ROUNDS rounds. In every round each document gets a new
question, so from round 2 on the document part of every prompt has been seen before.

Modes (all use the GPU KV cache and prefix caching; they differ when the KV cache is full):
  base       large KV cache, no request is preempted
  recompute  small KV cache. A preempted request's KV is dropped and computed again later
  swap       small KV cache. A preempted request's KV is copied to CPU memory and back
  lmcache    small KV cache, recompute, and LMCache keeps KV chunks in CPU memory for every request

Each run saves results/<mode>.json, then writes results/kv_cache_pressure.xlsx with every mode
saved so far (one sheet per metric, one column or row per mode).
"""
import json
import os
import random
import sys
import time
from pathlib import Path

MODES = ("base", "recompute", "swap", "lmcache")
if len(sys.argv) != 2 or sys.argv[1] not in MODES:
    sys.exit("usage: python3 kv_cache_pressure.py base|recompute|swap|lmcache")
MODE = sys.argv[1]

# Must be set before importing vllm
os.environ["VLLM_USE_V1"] = "0"  # swap exists only in the V0 engine
os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")
if MODE == "lmcache":
    os.environ["LMCACHE_USE_EXPERIMENTAL"] = "True"
    os.environ["LMCACHE_CHUNK_SIZE"] = "256"  # tokens per stored chunk
    os.environ["LMCACHE_LOCAL_CPU"] = "True"  # store chunks in CPU memory
    os.environ["LMCACHE_MAX_LOCAL_CPU_SIZE"] = "20"  # GB of CPU memory

import torch
from openpyxl import Workbook
from openpyxl.styles import Font
from vllm import LLM, SamplingParams
from vllm.config import KVTransferConfig
from vllm.forward_context import get_forward_context
from vllm.worker.cache_engine import CacheEngine


# ---------------------------------------------------------------- Settings

MODEL = "/data1/kdh/huggingface/Qwen3-4B"
NUM_DOCS = 48
DOC_LEN = 1024  # tokens
QUESTION_LEN = 64
OUTPUT_LEN = 256
NUM_ROUNDS = 5
LARGE_GPU_BLOCKS = 5000  # base: 11 GiB, everything fits
SMALL_GPU_BLOCKS = 2048  # other modes: 4.5 GiB, the documents alone need 3072 blocks
SWAP_SPACE_GIB = 8

# Saved with the result. Results are compared only if their settings are the same.
SETTINGS = {
    "docs": NUM_DOCS,
    "doc_len": DOC_LEN,
    "question_len": QUESTION_LEN,
    "output_len": OUTPUT_LEN,
    "rounds": NUM_ROUNDS,
    "large_blocks": LARGE_GPU_BLOCKS,
    "small_blocks": SMALL_GPU_BLOCKS,
}
RESULT_DIR = Path(__file__).resolve().parent / "results"


# ---------------------------------------------------------------- Measurement
# vLLM does not report these numbers. Each measure_*() function below replaces one vLLM or
# LMCache function with a new one that calls the original and also updates `stats`.

stats = {
    "prefill_tokens": 0,  # tokens the model really computed in prefill steps
    "swapped_blocks": 0,  # KV blocks moved by swap (out + in)
    "loaded_tokens": 0,  # tokens LMCache loaded from CPU memory
    "copy_seconds": 0.0,  # time of KV copies between GPU and CPU (swap or LMCache)
}


def gpu_time():
    """Current time, taken after the GPU has finished all queued work."""
    torch.cuda.synchronize()
    return time.perf_counter()


def measure_swap():
    original_swap_in = CacheEngine.swap_in
    original_swap_out = CacheEngine.swap_out

    def timed_swap_in(self, src_to_dst):  # CPU -> GPU
        start = gpu_time()
        original_swap_in(self, src_to_dst)
        stats["copy_seconds"] += gpu_time() - start

    def timed_swap_out(self, src_to_dst):  # GPU -> CPU
        start = gpu_time()
        original_swap_out(self, src_to_dst)
        stats["copy_seconds"] += gpu_time() - start

    CacheEngine.swap_in = timed_swap_in
    CacheEngine.swap_out = timed_swap_out


def measure_lmcache():
    from lmcache.experimental.cache_engine import LMCacheEngine
    original_retrieve = LMCacheEngine.retrieve
    original_store = LMCacheEngine.store

    def timed_retrieve(self, *args, **kwargs):  # CPU -> GPU
        start = gpu_time()
        retrieved_mask = original_retrieve(self, *args, **kwargs)  # True for each loaded token
        stats["copy_seconds"] += gpu_time() - start
        stats["loaded_tokens"] += retrieved_mask.sum().item()
        return retrieved_mask

    def timed_store(self, *args, **kwargs):  # GPU -> CPU
        start = gpu_time()
        original_store(self, *args, **kwargs)
        stats["copy_seconds"] += gpu_time() - start

    LMCacheEngine.retrieve = timed_retrieve
    LMCacheEngine.store = timed_store


def measure_scheduler(scheduler):
    original_schedule = scheduler._schedule

    def counted_schedule():
        outputs = original_schedule()
        stats["swapped_blocks"] += len(outputs.blocks_to_swap_out)
        stats["swapped_blocks"] += len(outputs.blocks_to_swap_in)
        return outputs

    scheduler._schedule = counted_schedule


def measure_prefill(model):
    # Runs before every forward pass of the model.
    # Prefix-cache hits and LMCache loads are already removed from input_ids here.
    def count_prefill_tokens(module, args, kwargs):
        if get_forward_context().attn_metadata.num_prefills > 0:
            stats["prefill_tokens"] += len(kwargs["input_ids"])

    model.register_forward_pre_hook(count_prefill_tokens, with_kwargs=True)


# ---------------------------------------------------------------- Helpers

def random_tokens(n):
    tokens = []
    for _ in range(n):
        tokens.append(random.randrange(1000, 100000))
    return tokens


def generate(llm, prompts, max_tokens):
    params = SamplingParams(temperature=0, max_tokens=max_tokens, ignore_eos=True)
    inputs = []
    for prompt in prompts:
        inputs.append({"prompt_token_ids": prompt})
    return llm.generate(inputs, params, use_tqdm=False)


def mean_ttft(outputs):
    """Mean time to first token: from the arrival of a request to its first output token."""
    ttfts = []
    for output in outputs:
        ttfts.append(output.metrics.first_token_time - output.metrics.arrival_time)
    return sum(ttfts) / len(ttfts)


def load_results():
    """Results of every mode that has a saved result with the same settings: mode -> result."""
    columns = {}
    for mode in MODES:
        path = RESULT_DIR / f"{mode}.json"
        if not path.exists():
            continue
        saved = json.loads(path.read_text())
        if saved["settings"] == SETTINGS:
            columns[mode] = saved["result"]
    return columns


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
    print(f"\nSaved: {path}")


def save_comparison_xlsx(columns):
    """One sheet per metric. Rows are modes, or rounds with one column per mode."""
    modes = list(columns)
    sheets = {}

    one_value_metrics = [  # (sheet name, metric)
        ("Total time", "Total time (s)"),
        ("Output throughput", "Output tokens/s"),
        ("Preemptions", "Preemptions"),
        ("Prefill tokens", "Prefill tokens computed"),
        ("Blocks swapped", "Blocks swapped (out + in)"),
        ("LMCache loaded tokens", "Tokens loaded by LMCache"),
        ("KV copy time", "KV copy time (s)"),
    ]
    for sheet_name, metric in one_value_metrics:
        rows = []
        for mode in modes:
            rows.append((mode, round(columns[mode][metric], 3)))
        sheets[sheet_name] = (("Mode", metric), rows)

    per_round_metrics = [  # (sheet name, metric with {} for the round number)
        ("Round time", "Round {} time (s)"),
        ("Round TTFT", "Round {} mean TTFT (s)"),
    ]
    for sheet_name, metric in per_round_metrics:
        rows = []
        for i in range(1, NUM_ROUNDS + 1):
            row = [i]
            for mode in modes:
                row.append(round(columns[mode][metric.format(i)], 3))
            rows.append(row)
        sheets[sheet_name] = (["Round"] + modes, rows)

    settings_rows = []
    for name, value in SETTINGS.items():
        settings_rows.append((name, value))
    settings_rows.append(("swap_space_gib", SWAP_SPACE_GIB))
    sheets["Settings"] = (("Setting", "Value"), settings_rows)

    save_xlsx(RESULT_DIR / "kv_cache_pressure.xlsx", sheets)


def print_comparison(columns):
    """Print one column per mode."""
    print(f"\n{NUM_DOCS} documents x {NUM_ROUNDS} rounds,"
          f" {DOC_LEN} + {QUESTION_LEN} input and {OUTPUT_LEN} output tokens")
    print(f"GPU KV blocks: base {LARGE_GPU_BLOCKS}, other modes {SMALL_GPU_BLOCKS}\n")

    header = " " * 28
    for mode in columns:
        header += f"{mode:>12}"
    print(header)

    for name in columns[MODE]:
        line = f"{name:<28}"
        for mode in columns:
            value = columns[mode][name]
            if float(value).is_integer():  # counts: no decimals
                line += f"{value:>12,.0f}"
            else:  # times and rates
                line += f"{value:>12,.2f}"
        print(line)


# ---------------------------------------------------------------- Main

def main():
    # 1. Prompts. The seed is fixed, so every mode gets the same prompts.
    random.seed(0)
    docs = []
    for _ in range(NUM_DOCS):
        docs.append(random_tokens(DOC_LEN))

    rounds = []  # rounds[r] = the NUM_DOCS prompts of round r
    for _ in range(NUM_ROUNDS):
        prompts = []
        for doc in docs:
            prompts.append(doc + random_tokens(QUESTION_LEN))  # same document, new question
        rounds.append(prompts)

    warmup_prompts = []
    for _ in range(4):
        warmup_prompts.append(random_tokens(DOC_LEN + QUESTION_LEN))

    # 2. Engine. The class-level functions are replaced before the engine is built.
    measure_swap()
    if MODE == "lmcache":
        measure_lmcache()

    if MODE == "base":
        # Enough GPU memory: no request is preempted
        llm = LLM(MODEL, max_model_len=4096, max_num_batched_tokens=8192, enable_prefix_caching=True,
                  num_gpu_blocks_override=LARGE_GPU_BLOCKS)
    elif MODE == "recompute":
        # A preempted request's KV is dropped; its prompt and output so far are computed again later
        llm = LLM(MODEL, max_model_len=4096, max_num_batched_tokens=8192, enable_prefix_caching=True,
                  num_gpu_blocks_override=SMALL_GPU_BLOCKS,
                  preemption_mode="recompute")
    elif MODE == "swap":
        # A preempted request's KV is copied to CPU memory and copied back when it resumes
        llm = LLM(MODEL, max_model_len=4096, max_num_batched_tokens=8192, enable_prefix_caching=True,
                  num_gpu_blocks_override=SMALL_GPU_BLOCKS,
                  preemption_mode="swap", swap_space=SWAP_SPACE_GIB)
    else:
        # A preempted request is computed again, but LMCache loads the stored part from CPU memory
        lmcache_config = KVTransferConfig(kv_connector="LMCacheConnector", kv_role="kv_both")
        llm = LLM(MODEL, max_model_len=4096, max_num_batched_tokens=8192, enable_prefix_caching=True,
                  num_gpu_blocks_override=SMALL_GPU_BLOCKS,
                  preemption_mode="recompute", kv_transfer_config=lmcache_config)

    scheduler = llm.llm_engine.scheduler[0]
    model = llm.llm_engine.model_executor.driver_worker.worker.model_runner.model
    measure_scheduler(scheduler)
    measure_prefill(model)

    # 3. Warm-up, not measured
    generate(llm, warmup_prompts, 16)
    for key in stats:
        stats[key] = 0
    preemptions_before = scheduler.num_cumulative_preemption

    # 4. Measured rounds
    round_seconds = []
    round_ttfts = []
    for prompts in rounds:
        start = time.perf_counter()
        outputs = generate(llm, prompts, OUTPUT_LEN)
        round_seconds.append(time.perf_counter() - start)
        round_ttfts.append(mean_ttft(outputs))

    # 5. Results
    total_seconds = sum(round_seconds)
    total_output_tokens = NUM_ROUNDS * NUM_DOCS * OUTPUT_LEN

    result = {}
    result["Total time (s)"] = total_seconds
    result["Output tokens/s"] = total_output_tokens / total_seconds
    for i in range(NUM_ROUNDS):
        result[f"Round {i + 1} time (s)"] = round_seconds[i]
    for i in range(NUM_ROUNDS):
        result[f"Round {i + 1} mean TTFT (s)"] = round_ttfts[i]
    result["Preemptions"] = scheduler.num_cumulative_preemption - preemptions_before
    result["Prefill tokens computed"] = stats["prefill_tokens"]
    result["Blocks swapped (out + in)"] = stats["swapped_blocks"]
    result["Tokens loaded by LMCache"] = stats["loaded_tokens"]
    result["KV copy time (s)"] = stats["copy_seconds"]

    RESULT_DIR.mkdir(exist_ok=True)
    saved = {"settings": SETTINGS, "result": result}
    (RESULT_DIR / f"{MODE}.json").write_text(json.dumps(saved, indent=2))

    columns = load_results()
    print_comparison(columns)
    save_comparison_xlsx(columns)

    if MODE == "lmcache":
        from lmcache.experimental.cache_engine import LMCacheEngineBuilder
        LMCacheEngineBuilder.destroy("vllm-instance")  # stops LMCache's background thread


if __name__ == "__main__":
    main()
