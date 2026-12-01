"""
GPU memory used by each tensor in vLLM 0.8.5 (V1 engine, single GPU, offline).

Starts the engine, then lists the GPU tensors vLLM keeps:
weights, model buffers, KV cache and the buffers of the model runner.
The tables are printed and saved to results/memory_profile.xlsx, one sheet per table.
"""
import os

# Must be set before importing vllm
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # engine in this process, so its tensors can be read
os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")  # hide vLLM INFO logs

import re
import sys
from pathlib import Path

import torch
from openpyxl import Workbook
from openpyxl.styles import Font
from vllm import LLM

MODEL = sys.argv[1] if len(sys.argv) > 1 else "/data1/kdh/huggingface/Qwen3-4B"
MAX_MODEL_LEN = 8192
GPU_MEMORY_UTILIZATION = 0.9
RESULT_PATH = Path(__file__).resolve().parent / "results" / "memory_profile.xlsx"

TENSOR_SHEET_HEADER = ("Name (N = layer index)", "Count", "Shape", "Dtype", "One tensor (MB)", "Total (MB)")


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


def group_tensors(named_tensors):
    """Group the same tensor of every layer into one row, largest total first.

    The layer index in the name is replaced by N ("model.layers.3.mlp" -> "model.layers.N.mlp"),
    and "count" is the number of layers.
    Returns rows of (total bytes, bytes of one tensor, name, count, shape, dtype).
    """
    groups = {}  # (name, shape, dtype) -> [count, bytes of one tensor]
    for name, tensor in named_tensors:
        name = re.sub(r"\.\d+\.", ".N.", name)
        key = (name, tuple(tensor.shape), str(tensor.dtype))
        if key not in groups:
            groups[key] = [0, tensor.nbytes]
        groups[key][0] += 1

    rows = []
    for (name, shape, dtype), (count, one_size) in groups.items():
        rows.append((count * one_size, one_size, name, count, shape, dtype))
    rows.sort(reverse=True)  # largest total first
    return rows


def print_tensors(title, rows):
    printed = []
    for total_size, one_size, name, count, shape, dtype in rows:
        printed.append((format_size(total_size), name, count, format_size(one_size), shape, dtype))
    print(f"\n== {title} ==")
    print_table(("Total", "Name (N = layer index)", "Count", "One tensor", "Shape", "Dtype"), printed)


def tensor_sheet(rows):
    """The rows of group_tensors() for the Excel file: sizes as numbers in MB."""
    sheet_rows = []
    for total_size, one_size, name, count, shape, dtype in rows:
        sheet_rows.append((name, count, str(list(shape)), dtype,
                           round(one_size / 1e6, 2), round(total_size / 1e6, 2)))
    return (TENSOR_SHEET_HEADER, sheet_rows)


def main():
    # enforce_eager: no CUDA graphs, so no graph memory is mixed into the numbers
    llm = LLM(MODEL, max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
              enforce_eager=True, use_tqdm_on_load=False)
    runner = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner

    # 1. Collect the tensors, with a name for each
    weights = list(runner.model.named_parameters())
    model_buffers = list(runner.model.named_buffers())

    kv_caches = []
    for i, tensor in enumerate(runner.kv_caches):
        kv_caches.append((f"layers.{i}.kv_cache", tensor))

    runner_buffers = []  # input ids, positions, etc., allocated once for the largest batch
    for name, value in vars(runner).items():
        if torch.is_tensor(value) and value.is_cuda:
            runner_buffers.append((f"runner.{name}", value))

    # 2. Size of each tensor
    weight_rows = group_tensors(weights)
    model_buffer_rows = group_tensors(model_buffers)
    kv_cache_rows = group_tensors(kv_caches)
    runner_buffer_rows = group_tensors(runner_buffers)

    print_tensors("Weights", weight_rows)
    print_tensors("Model buffers", model_buffer_rows)
    print_tensors("KV cache", kv_cache_rows)
    print_tensors("Buffers of the model runner", runner_buffer_rows)

    # 3. Totals, and the rest of the GPU memory that is not in these tensors
    weight_bytes = unique_bytes([tensor for _, tensor in weights])
    model_buffer_bytes = unique_bytes([tensor for _, tensor in model_buffers])
    kv_cache_bytes = unique_bytes([tensor for _, tensor in kv_caches])
    runner_buffer_bytes = unique_bytes([tensor for _, tensor in runner_buffers])

    allocated = torch.cuda.memory_allocated()  # all live PyTorch tensors
    reserved = torch.cuda.memory_reserved()  # allocated + memory PyTorch keeps for reuse
    free, total = torch.cuda.mem_get_info()
    gpu_used = total - free

    other_tensor_bytes = allocated - weight_bytes - model_buffer_bytes - kv_cache_bytes - runner_buffer_bytes

    totals = [
        ("Weights", weight_bytes),
        ("Model buffers", model_buffer_bytes),
        ("KV cache", kv_cache_bytes),
        ("Buffers of the model runner", runner_buffer_bytes),
        ("Other tensors", other_tensor_bytes),
        ("Kept by PyTorch for reuse (reserved - allocated)", reserved - allocated),
        ("Outside PyTorch (CUDA context, other processes, etc.)", gpu_used - reserved),
        ("Total GPU memory used", gpu_used),
    ]
    printed = []
    total_sheet_rows = []
    for what, size in totals:
        printed.append((format_size(size), what))
        total_sheet_rows.append((what, round(size / 1e6, 1)))
    print("\n== Totals ==")
    print_table(("Size", "What"), printed)

    # 4. Excel file, one sheet per table
    settings_rows = [
        ("Model", MODEL),
        ("Max model len", MAX_MODEL_LEN),
        ("GPU memory utilization", GPU_MEMORY_UTILIZATION),
        ("CUDA graphs", "off (enforce_eager)"),
        ("GPU total (MB)", round(total / 1e6, 1)),
    ]
    sheets = {
        "Totals": (("What", "Size (MB)"), total_sheet_rows),
        "Weights": tensor_sheet(weight_rows),
        "Model buffers": tensor_sheet(model_buffer_rows),
        "KV cache": tensor_sheet(kv_cache_rows),
        "Model runner buffers": tensor_sheet(runner_buffer_rows),
        "Settings": (("Setting", "Value"), settings_rows),
    }
    save_xlsx(RESULT_PATH, sheets)


if __name__ == "__main__":
    main()
