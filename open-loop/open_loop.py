"""
Open-loop load test in vLLM 0.8.5 (V1 engine, single GPU, offline).

Requests arrive at random times (Poisson) at a fixed rate, whether or not the engine has caught up.
Requests that cannot start yet wait in the queue, so when the rate is above what the GPU can serve,
the queue and the latency keep growing. This answers "how many requests per second can it handle".

For each rate, requests arrive for DURATION seconds, and the run goes on until every request has
finished.

Datasets:
  fixed     every request has INPUT_LEN random tokens and OUTPUT_LEN output tokens,
            the same size as in batch_tradeoff.py (closed-loop), so the two can be compared
  sharegpt  real conversations: the first user message is the prompt, and the length of the first
            reply is the output length (filtered like vLLM's own benchmark)

Each run saves results/open_loop_<dataset>_<max tokens per step>.json, then writes
results/open_loop.xlsx with every run saved so far (one sheet per metric, one row per run and rate).
"""
import json
import math
import os
import random
import sys
import time
from pathlib import Path

DATASETS = ("fixed", "sharegpt")
if len(sys.argv) not in (2, 3) or sys.argv[1] not in DATASETS:
    sys.exit("usage: python3 open_loop.py fixed|sharegpt [max tokens per step, default 2048]")
DATASET = sys.argv[1]

# Most tokens (prefill chunks + decodes) in one engine step.
# 2048 is vLLM's default for LLMEngine and for `vllm serve` on a 24 GB GPU; the LLM class
# (used by batch_tradeoff.py) uses 8192.
MAX_NUM_BATCHED_TOKENS = 2048
if len(sys.argv) == 3:
    MAX_NUM_BATCHED_TOKENS = int(sys.argv[2])

# Must be set before importing vllm
os.environ["VLLM_USE_V1"] = "1"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # engine in this process, so its queues can be read
os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")

from openpyxl import Workbook
from openpyxl.styles import Font
from transformers import AutoTokenizer
from vllm import EngineArgs, LLMEngine, SamplingParams


# ---------------------------------------------------------------- Settings

MODEL = "/data1/kdh/huggingface/Qwen3-4B"
SHAREGPT_PATH = Path("/data1/kdh/datasets/ShareGPT_V3_unfiltered_cleaned_split.json")

# Requests per second. ShareGPT requests are shorter on average, so the GPU can take more of them.
RATES = {
    "fixed": [1, 2, 3, 4, 5, 6, 7, 8],
    "sharegpt": [2, 4, 6, 8, 10, 12, 16, 20],
}
DURATION = 60.0  # seconds during which requests arrive, for each rate
INPUT_LEN = 1024  # fixed dataset: tokens, the same as batch_tradeoff.py
OUTPUT_LEN = 128
SHAREGPT_SAMPLES = 2000  # conversations kept from ShareGPT; requests are drawn from them

# SLO of a request: first token within TTFT_SLO, and on average one token every TPOT_SLO after that
TTFT_SLO = 1.0  # seconds
TPOT_SLO = 0.1  # seconds

# Saved with the result. Results are put in the same Excel file only if their settings are the same.
SETTINGS = {
    "duration": DURATION,
    "fixed_input_len": INPUT_LEN,
    "fixed_output_len": OUTPUT_LEN,
    "ttft_slo": TTFT_SLO,
    "tpot_slo": TPOT_SLO,
}
RESULT_DIR = Path(__file__).resolve().parent / "results"


# ---------------------------------------------------------------- Requests

def random_tokens(n):
    tokens = []
    for _ in range(n):
        tokens.append(random.randrange(1000, 100000))
    return tokens


def load_sharegpt(count):
    """(prompt token ids, output length) pairs from ShareGPT.

    The first message of a conversation is the prompt, and the token length of the first reply is
    the output length. Like vLLM's benchmark, pairs with a prompt or reply under 4 tokens, a prompt
    over 1024 tokens, or more than 2048 tokens in total are skipped.
    """
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    conversations = json.loads(SHAREGPT_PATH.read_text())
    random.shuffle(conversations)

    samples = []
    for conversation in conversations:
        turns = conversation["conversations"]
        if len(turns) < 2:
            continue
        prompt = tokenizer(turns[0]["value"]).input_ids
        output_len = len(tokenizer(turns[1]["value"]).input_ids)
        if len(prompt) < 4 or output_len < 4:  # too short
            continue
        if len(prompt) > 1024 or len(prompt) + output_len > 2048:  # too long
            continue
        samples.append((prompt, output_len))
        if len(samples) == count:
            break
    return samples


def make_requests(rate, sharegpt_samples):
    """Requests whose arrival times (seconds after the start) follow a Poisson process.

    sharegpt_samples: None for the fixed dataset.
    """
    requests = []
    arrival = 0.0
    while True:
        arrival += random.expovariate(rate)  # random gap between two arrivals, mean 1 / rate
        if arrival > DURATION:
            break
        if sharegpt_samples is None:
            prompt = random_tokens(INPUT_LEN)
            output_len = OUTPUT_LEN
        else:
            prompt, output_len = random.choice(sharegpt_samples)
        requests.append({"id": f"{rate}-{len(requests)}", "arrival": arrival,
                         "prompt": prompt, "output_len": output_len})
    return requests


# ---------------------------------------------------------------- Run and measure

def run(engine, scheduler, requests):
    """Add each request at its arrival time and step the engine until every request has finished.

    `requests` must be sorted by arrival time.
    Returns:
      token_times: request id -> list of the times (seconds after the start) of its output tokens
      queue: one (time, running requests, waiting requests) entry after every step
    """
    token_times = {}
    for request in requests:
        token_times[request["id"]] = []
    queue = []

    next_index = 0  # first request not yet added to the engine
    start = time.perf_counter()
    while next_index < len(requests) or engine.has_unfinished_requests():
        # Add every request whose arrival time has passed
        now = time.perf_counter() - start
        while next_index < len(requests) and requests[next_index]["arrival"] <= now:
            request = requests[next_index]
            params = SamplingParams(temperature=0, max_tokens=request["output_len"], ignore_eos=True)
            engine.add_request(request["id"], {"prompt_token_ids": request["prompt"]}, params)
            next_index += 1

        # Nothing to run yet: wait for the next arrival
        if not engine.has_unfinished_requests():
            time.sleep(requests[next_index]["arrival"] - now)
            continue

        # One step of the engine, then record the tokens it produced and the queue sizes
        outputs = engine.step()
        now = time.perf_counter() - start
        for output in outputs:
            times = token_times[output.request_id]
            num_tokens = len(output.outputs[0].token_ids)  # all tokens so far
            while len(times) < num_tokens:
                times.append(now)
        queue.append((now, len(scheduler.running), len(scheduler.waiting)))

    return token_times, queue


def percentile(values, p):
    """p-th percentile (0 to 100) by the nearest-rank method."""
    ordered = sorted(values)
    rank = math.ceil(p / 100 * len(ordered))
    return ordered[max(rank, 1) - 1]


def summarize(rate, requests, token_times, queue):
    """All metrics of one rate."""
    ttfts = []  # seconds
    tpots = []  # seconds per output token after the first one
    latencies = []  # arrival to last token, seconds
    ttft_ok = 0
    tpot_ok = 0
    both_ok = 0
    end_time = 0.0
    input_tokens = 0
    output_tokens = 0

    for request in requests:
        times = token_times[request["id"]]
        ttft = times[0] - request["arrival"]
        tpot = (times[-1] - times[0]) / (len(times) - 1)
        ttfts.append(ttft)
        tpots.append(tpot)
        latencies.append(times[-1] - request["arrival"])
        if ttft <= TTFT_SLO:
            ttft_ok += 1
        if tpot <= TPOT_SLO:
            tpot_ok += 1
        if ttft <= TTFT_SLO and tpot <= TPOT_SLO:
            both_ok += 1
        end_time = max(end_time, times[-1])
        input_tokens += len(request["prompt"])
        output_tokens += len(times)

    running = []
    waiting = []
    for _, num_running, num_waiting in queue:
        running.append(num_running)
        waiting.append(num_waiting)

    n = len(requests)
    return {
        "Rate (req/s)": rate,
        "Requests": n,
        "Mean input tokens": input_tokens / n,
        "Mean output tokens": output_tokens / n,
        "End time (s)": end_time,  # longer than DURATION when the queue had to drain
        "Throughput (req/s)": n / end_time,
        "Output tokens/s": output_tokens / end_time,
        "Goodput (req/s)": both_ok / end_time,  # requests that met both SLOs, per second
        "TTFT p50 (s)": percentile(ttfts, 50),
        "TTFT p90 (s)": percentile(ttfts, 90),
        "TTFT p99 (s)": percentile(ttfts, 99),
        "TPOT p50 (ms)": percentile(tpots, 50) * 1000,
        "TPOT p99 (ms)": percentile(tpots, 99) * 1000,
        "Latency p50 (s)": percentile(latencies, 50),
        "Latency p99 (s)": percentile(latencies, 99),
        "TTFT SLO met (%)": ttft_ok / n * 100,
        "TPOT SLO met (%)": tpot_ok / n * 100,
        "Both SLOs met (%)": both_ok / n * 100,
        "Mean running requests": sum(running) / len(running),
        "Max running requests": max(running),
        "Max waiting requests": max(waiting),
    }


# ---------------------------------------------------------------- Excel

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


def metric_sheet(all_results, names):
    """A sheet with the run, the rate and the given metrics, one row per run and rate."""
    header = ["Dataset", "Max tokens per step", "Rate (req/s)"] + names
    rows = []
    for dataset, max_tokens, result in all_results:
        row = [dataset, max_tokens, result["Rate (req/s)"]]
        for name in names:
            row.append(round(result[name], 3))
        rows.append(row)
    return (header, rows)


def save_all_xlsx():
    """open_loop.xlsx with every run that has a saved result with the same settings."""
    all_results = []  # (dataset, max tokens per step, result of one rate)
    run_rows = []  # one row per run
    for path in sorted(RESULT_DIR.glob("open_loop_*.json")):
        saved = json.loads(path.read_text())
        if saved["settings"] != SETTINGS:
            continue
        dataset = saved["dataset"]
        max_tokens = saved["max_num_batched_tokens"]
        run_rows.append((dataset, max_tokens, saved["max_requests_in_kv"]))
        for result in saved["results"]:
            all_results.append((dataset, max_tokens, result))

    metric_names = list(all_results[0][2].keys())
    metric_names.remove("Rate (req/s)")

    settings_rows = [("Model", MODEL)]
    for name, value in SETTINGS.items():
        settings_rows.append((name, value))

    sheets = {
        "Summary": metric_sheet(all_results, metric_names),
        "Throughput": metric_sheet(all_results, ["Throughput (req/s)", "Output tokens/s", "Goodput (req/s)"]),
        "TTFT": metric_sheet(all_results, ["TTFT p50 (s)", "TTFT p90 (s)", "TTFT p99 (s)"]),
        "TPOT": metric_sheet(all_results, ["TPOT p50 (ms)", "TPOT p99 (ms)"]),
        "Latency": metric_sheet(all_results, ["Latency p50 (s)", "Latency p99 (s)"]),
        "SLO": metric_sheet(all_results, ["TTFT SLO met (%)", "TPOT SLO met (%)", "Both SLOs met (%)"]),
        "Queue": metric_sheet(all_results, ["Mean running requests", "Max running requests",
                                            "Max waiting requests", "End time (s)"]),
        "Request size": metric_sheet(all_results, ["Requests", "Mean input tokens", "Mean output tokens"]),
        "Runs": (("Dataset", "Max tokens per step", "Requests of 1152 tokens that fit in the KV cache"),
                 run_rows),
        "Settings": (("Setting", "Value"), settings_rows),
    }
    save_xlsx(RESULT_DIR / "open_loop.xlsx", sheets)


# ---------------------------------------------------------------- Main

def main():
    random.seed(0)
    sharegpt_samples = None
    if DATASET == "sharegpt":
        sharegpt_samples = load_sharegpt(SHAREGPT_SAMPLES)

    # Prefix caching off: a hit (e.g. the same ShareGPT prompt drawn twice) would blur the numbers
    args = EngineArgs(model=MODEL, max_model_len=4096, gpu_memory_utilization=0.9,
                      enable_prefix_caching=False, max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS)
    engine = LLMEngine.from_engine_args(args)
    scheduler = engine.engine_core.engine_core.scheduler
    kv_blocks = scheduler.kv_cache_manager.num_gpu_blocks
    block_size = engine.cache_config.block_size
    max_requests_in_kv = kv_blocks // math.ceil((INPUT_LEN + OUTPUT_LEN) / block_size)

    # Warm-up, not measured: a few requests at once
    warmup = []
    for i in range(8):
        warmup.append({"id": f"warmup-{i}", "arrival": 0.0, "prompt": random_tokens(INPUT_LEN),
                       "output_len": OUTPUT_LEN})
    run(engine, scheduler, warmup)

    # One run per rate. The engine is empty between two runs.
    results = []
    timelines = {}  # rate -> queue sizes over time, saved to json for plotting later
    for rate in RATES[DATASET]:
        requests = make_requests(rate, sharegpt_samples)
        token_times, queue = run(engine, scheduler, requests)
        result = summarize(rate, requests, token_times, queue)
        results.append(result)
        timelines[rate] = queue
        print(f"rate {rate}/s: {result['Throughput (req/s)']:.2f} req/s served,"
              f" TTFT p99 {result['TTFT p99 (s)']:.2f} s, SLO met {result['Both SLOs met (%)']:.0f}%",
              flush=True)

    # Print every metric, one column per rate
    print(f"\nDataset {DATASET}, at most {MAX_NUM_BATCHED_TOKENS} tokens per step,"
          f" requests arrive for {DURATION:.0f} s per rate."
          f" SLO: TTFT <= {TTFT_SLO} s, TPOT <= {TPOT_SLO * 1000:.0f} ms")
    print(f"KV cache: {max_requests_in_kv} requests of {INPUT_LEN + OUTPUT_LEN} tokens at once\n")
    for name in results[0]:
        line = f"{name:<24}"
        for result in results:
            line += f"{result[name]:>10,.2f}"
        print(line)

    # Save
    saved = {
        "settings": SETTINGS,
        "dataset": DATASET,
        "max_num_batched_tokens": MAX_NUM_BATCHED_TOKENS,
        "max_requests_in_kv": max_requests_in_kv,
        "results": results,
        "timelines": timelines,
    }
    RESULT_DIR.mkdir(exist_ok=True)
    (RESULT_DIR / f"open_loop_{DATASET}_{MAX_NUM_BATCHED_TOKENS}.json").write_text(json.dumps(saved))
    save_all_xlsx()


if __name__ == "__main__":
    main()
