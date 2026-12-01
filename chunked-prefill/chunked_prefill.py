"""
SLO of short requests when a few very long prompts arrive, with and without chunked prefill.
vLLM 0.8.5, V0 engine (chunked prefill can be turned off only in V0), single GPU.

Workload (the same in every mode):
  short requests  arrive at random times (Poisson, SHORT_RATE per second) for SHORT_DURATION seconds
  long requests   NUM_LONG prompts of LONG_INPUT_LEN tokens arrive together at LONG_ARRIVAL seconds,
                  ahead of the short requests that come after them

Modes:
  no_long     no long requests, no chunked prefill: the SLO without interference
  no_chunk    no chunked prefill. A prefill step runs alone, so while a long prompt is prefilled
              no running request gets a token, and new requests wait behind it
  chunk_2048  chunked prefill, at most 2048 tokens per step. Decodes are scheduled first
  chunk_512   chunked prefill, at most 512 tokens per step

Requests are added to the engine at their arrival time and the engine is stepped by hand,
so the time of every output token is known.

Each run saves results/<mode>.json, then writes results/chunked_prefill.xlsx with every mode
saved so far (one sheet per metric, one row per mode).
"""
import json
import math
import os
import random
import sys
import time
from pathlib import Path

MODES = ("no_long", "no_chunk", "chunk_2048", "chunk_512")
if len(sys.argv) != 2 or sys.argv[1] not in MODES:
    sys.exit("usage: python3 chunked_prefill.py no_long|no_chunk|chunk_2048|chunk_512")
MODE = sys.argv[1]

# Must be set before importing vllm
os.environ["VLLM_USE_V1"] = "0"  # V1 always uses chunked prefill
os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")

from openpyxl import Workbook
from openpyxl.styles import Font
from vllm import EngineArgs, LLMEngine, SamplingParams


# ---------------------------------------------------------------- Settings

MODEL = "/data1/kdh/huggingface/Qwen3-4B"

SHORT_RATE = 4.0  # short requests per second
SHORT_DURATION = 30.0  # seconds during which short requests arrive
SHORT_INPUT_LEN = 512  # tokens
SHORT_OUTPUT_LEN = 128

NUM_LONG = 2
LONG_ARRIVAL = 10.0  # seconds after the start
LONG_INPUT_LEN = 16384
LONG_OUTPUT_LEN = 16

MAX_MODEL_LEN = LONG_INPUT_LEN + 1024  # without chunked prefill, one step must hold a whole prompt
# V0 does not count CUDA graph memory when it sizes the KV cache, so leave more room than 0.9
GPU_MEMORY_UTILIZATION = 0.8

# SLO of a short request: first token within TTFT_SLO, and every next token within TBT_SLO
TTFT_SLO = 1.0  # seconds
TBT_SLO = 0.2  # seconds

# Saved with the result. Results are compared only if their settings are the same.
SETTINGS = {
    "short_rate": SHORT_RATE,
    "short_duration": SHORT_DURATION,
    "short_input_len": SHORT_INPUT_LEN,
    "short_output_len": SHORT_OUTPUT_LEN,
    "num_long": NUM_LONG,
    "long_arrival": LONG_ARRIVAL,
    "long_input_len": LONG_INPUT_LEN,
    "long_output_len": LONG_OUTPUT_LEN,
    "ttft_slo": TTFT_SLO,
    "tbt_slo": TBT_SLO,
}
RESULT_DIR = Path(__file__).resolve().parent / "results"


# ---------------------------------------------------------------- Helpers

def random_tokens(n):
    tokens = []
    for _ in range(n):
        tokens.append(random.randrange(1000, 100000))
    return tokens


def make_request(request_id, kind, arrival, input_len, output_len):
    return {
        "id": request_id,
        "kind": kind,  # "short" or "long"
        "arrival": arrival,  # seconds after the start
        "prompt": random_tokens(input_len),
        "output_len": output_len,
    }


def percentile(values, p):
    """p-th percentile (0 to 100) by the nearest-rank method."""
    ordered = sorted(values)
    rank = math.ceil(p / 100 * len(ordered))
    return ordered[max(rank, 1) - 1]


def run(engine, requests):
    """Add each request at its arrival time and step the engine until every request has finished.

    `requests` must be sorted by arrival time.
    Returns: request id -> list of the times (seconds after the start) of its output tokens.
    """
    token_times = {}
    for request in requests:
        token_times[request["id"]] = []

    next_index = 0  # first request not yet added to the engine
    start = time.perf_counter()
    while next_index < len(requests) or engine.has_unfinished_requests():
        # Add every request whose arrival time has passed
        now = time.perf_counter() - start
        while next_index < len(requests) and requests[next_index]["arrival"] <= now:
            request = requests[next_index]
            params = SamplingParams(temperature=0, max_tokens=request["output_len"],
                                    ignore_eos=True, detokenize=False)
            engine.add_request(request["id"], {"prompt_token_ids": request["prompt"]}, params)
            next_index += 1

        # Nothing to run yet: wait for the next arrival
        if not engine.has_unfinished_requests():
            time.sleep(requests[next_index]["arrival"] - now)
            continue

        # One step of the engine, then record the tokens it produced
        outputs = engine.step()
        now = time.perf_counter() - start
        for output in outputs:
            times = token_times[output.request_id]
            num_tokens = len(output.outputs[0].token_ids)  # all tokens so far
            while len(times) < num_tokens:
                times.append(now)

    return token_times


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
    """One sheet per metric, one row per mode."""
    sheet_metrics = [  # (sheet name, metrics in that sheet)
        ("Short TTFT", ["Short TTFT p50 (s)", "Short TTFT p90 (s)", "Short TTFT p99 (s)", "Short TTFT max (s)"]),
        ("Short TBT", ["Short TBT p50 (ms)", "Short TBT p99 (ms)", "Short TBT max (ms)"]),
        ("SLO", ["TTFT SLO met (% of requests)", "TBT SLO met (% of tokens)", "Both SLOs met (% of requests)"]),
        ("Long requests", ["Long TTFT mean (s)", "Long latency mean (s)"]),
        ("Throughput", ["Total time (s)", "Output tokens/s", "Short requests"]),
    ]
    sheets = {}
    for sheet_name, metrics in sheet_metrics:
        rows = []
        for mode in columns:
            row = [mode]
            for metric in metrics:
                value = columns[mode][metric]
                if value is not None:  # None: no long requests in this mode (left empty)
                    value = round(value, 3)
                row.append(value)
            rows.append(row)
        sheets[sheet_name] = (["Mode"] + metrics, rows)

    settings_rows = []
    for name, value in SETTINGS.items():
        settings_rows.append((name, value))
    settings_rows.append(("gpu_memory_utilization", GPU_MEMORY_UTILIZATION))
    sheets["Settings"] = (("Setting", "Value"), settings_rows)

    save_xlsx(RESULT_DIR / "chunked_prefill.xlsx", sheets)


def print_comparison(columns):
    """Print one column per mode."""
    print(f"\nShort: {SHORT_RATE}/s for {SHORT_DURATION:.0f} s, {SHORT_INPUT_LEN} in / {SHORT_OUTPUT_LEN} out."
          f" Long: {NUM_LONG} x {LONG_INPUT_LEN} in / {LONG_OUTPUT_LEN} out at {LONG_ARRIVAL:.0f} s")
    print(f"SLO: TTFT <= {TTFT_SLO} s, TBT <= {TBT_SLO * 1000:.0f} ms\n")

    header = " " * 34
    for mode in columns:
        header += f"{mode:>12}"
    print(header)

    for name in columns[MODE]:
        line = f"{name:<34}"
        for mode in columns:
            value = columns[mode][name]
            if value is None:  # no long requests in this mode
                line += f"{'-':>12}"
            elif float(value).is_integer():  # counts: no decimals
                line += f"{value:>12,.0f}"
            else:
                line += f"{value:>12,.2f}"
        print(line)


# ---------------------------------------------------------------- Main

def main():
    # 1. Requests. The seed is fixed, so every mode gets the same requests and arrival times.
    random.seed(0)
    requests = []
    arrival = 0.0
    while True:
        arrival += random.expovariate(SHORT_RATE)  # random gap between two arrivals
        if arrival > SHORT_DURATION:
            break
        requests.append(make_request(f"short-{len(requests)}", "short", arrival,
                                     SHORT_INPUT_LEN, SHORT_OUTPUT_LEN))

    long_requests = []  # made in every mode, so the random numbers stay the same
    for i in range(NUM_LONG):
        long_requests.append(make_request(f"long-{i}", "long", LONG_ARRIVAL,
                                          LONG_INPUT_LEN, LONG_OUTPUT_LEN))
    if MODE != "no_long":
        requests.extend(long_requests)
    requests.sort(key=lambda request: request["arrival"])

    warmup = [make_request("warmup-long", "long", 0.0, LONG_INPUT_LEN, 2)]
    for i in range(4):
        warmup.append(make_request(f"warmup-{i}", "short", 0.0, SHORT_INPUT_LEN, 16))

    # 2. Engine
    if MODE == "no_long" or MODE == "no_chunk":
        args = EngineArgs(model=MODEL, max_model_len=MAX_MODEL_LEN, enable_prefix_caching=False,
                          gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
                          enable_chunked_prefill=False, max_num_batched_tokens=MAX_MODEL_LEN)
    elif MODE == "chunk_2048":
        args = EngineArgs(model=MODEL, max_model_len=MAX_MODEL_LEN, enable_prefix_caching=False,
                          gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
                          enable_chunked_prefill=True, max_num_batched_tokens=2048)
    else:
        args = EngineArgs(model=MODEL, max_model_len=MAX_MODEL_LEN, enable_prefix_caching=False,
                          gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
                          enable_chunked_prefill=True, max_num_batched_tokens=512)
    engine = LLMEngine.from_engine_args(args)

    # 3. Warm-up, not measured
    run(engine, warmup)

    # 4. Measured run
    token_times = run(engine, requests)

    # 5. Per-request numbers
    short_ttfts = []  # seconds
    short_tbts = []  # seconds between two tokens of the same request, all short requests
    ttft_ok = 0  # short requests with TTFT <= TTFT_SLO
    both_ok = 0  # short requests with TTFT <= TTFT_SLO and every TBT <= TBT_SLO
    long_ttfts = []
    long_latencies = []  # arrival to last token
    raw = []  # saved for plotting a timeline later

    for request in requests:
        times = token_times[request["id"]]
        ttft = times[0] - request["arrival"]
        tbts = []
        for k in range(1, len(times)):
            tbts.append(times[k] - times[k - 1])

        if request["kind"] == "short":
            short_ttfts.append(ttft)
            short_tbts.extend(tbts)
            if ttft <= TTFT_SLO:
                ttft_ok += 1
                if max(tbts) <= TBT_SLO:
                    both_ok += 1
        else:
            long_ttfts.append(ttft)
            long_latencies.append(times[-1] - request["arrival"])

        raw.append({"id": request["id"], "kind": request["kind"], "arrival": request["arrival"],
                    "token_times": times})

    tbt_ok = 0  # short-request tokens with TBT <= TBT_SLO
    for tbt in short_tbts:
        if tbt <= TBT_SLO:
            tbt_ok += 1

    num_short = len(short_ttfts)
    total_seconds = 0.0
    total_output_tokens = 0
    for request in requests:
        times = token_times[request["id"]]
        total_seconds = max(total_seconds, times[-1])
        total_output_tokens += len(times)

    # 6. Result
    result = {}
    result["Short requests"] = num_short
    result["Short TTFT p50 (s)"] = percentile(short_ttfts, 50)
    result["Short TTFT p90 (s)"] = percentile(short_ttfts, 90)
    result["Short TTFT p99 (s)"] = percentile(short_ttfts, 99)
    result["Short TTFT max (s)"] = max(short_ttfts)
    result["Short TBT p50 (ms)"] = percentile(short_tbts, 50) * 1000
    result["Short TBT p99 (ms)"] = percentile(short_tbts, 99) * 1000
    result["Short TBT max (ms)"] = max(short_tbts) * 1000
    result["TTFT SLO met (% of requests)"] = ttft_ok / num_short * 100
    result["TBT SLO met (% of tokens)"] = tbt_ok / len(short_tbts) * 100
    result["Both SLOs met (% of requests)"] = both_ok / num_short * 100
    if long_ttfts:
        result["Long TTFT mean (s)"] = sum(long_ttfts) / len(long_ttfts)
        result["Long latency mean (s)"] = sum(long_latencies) / len(long_latencies)
    else:
        result["Long TTFT mean (s)"] = None
        result["Long latency mean (s)"] = None
    result["Total time (s)"] = total_seconds
    result["Output tokens/s"] = total_output_tokens / total_seconds

    RESULT_DIR.mkdir(exist_ok=True)
    saved = {"settings": SETTINGS, "result": result, "requests": raw}
    (RESULT_DIR / f"{MODE}.json").write_text(json.dumps(saved, indent=1))

    columns = load_results()
    print_comparison(columns)
    save_comparison_xlsx(columns)


if __name__ == "__main__":
    main()
