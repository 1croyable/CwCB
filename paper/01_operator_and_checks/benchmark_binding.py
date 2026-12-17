import argparse
import json
from pathlib import Path
import statistics
import sys
import time
import torch

PAPER_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PAPER_DIR.parent
for path in (str(REPO_ROOT), str(PAPER_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from cwcb import circular_bind

SHAPES = (
    (4, 2, 256, 16, 64, 8),
    (2, 4, 256, 32, 64, 8),
    (2, 12, 512, 128, 64, 8),
)


def measure_alternating(cases, repeats, rounds=5):
    samples = {name: [] for name in cases}
    for round_idx in range(rounds):
        order = list(cases) if round_idx % 2 == 0 else list(reversed(cases))
        for name in order:
            torch.cuda.synchronize()
            started = time.perf_counter()
            for _ in range(repeats):
                cases[name]()
            torch.cuda.synchronize()
            samples[name].append((time.perf_counter() - started) * 1000.0 / repeats)

    result = {name: {"ms": statistics.median(vals), "rounds_ms": vals} for name, vals in samples.items()}
    result["speedup"] = result["torch"]["ms"] / result["cuda"]["ms"]
    return result


def benchmark_shape(shape, use_graph, repeats):
    batch, heads, steps, channels, width, rank = shape
    inputs = [
        torch.randn(batch, heads, steps, width, device="cuda", requires_grad=True),
        torch.randn(batch, heads, steps, rank, device="cuda", requires_grad=True),
        torch.randn(heads, channels, rank, width, device="cuda", requires_grad=True),
    ]
    with torch.no_grad():
        inputs[2].mul_(0.02)

    ref_out = circular_bind(*inputs, backend="torch")
    cuda_out = circular_bind(*inputs, backend="cuda")
    upstream = torch.randn_like(ref_out)
    ref_grads = torch.autograd.grad(ref_out, inputs, upstream)
    cuda_grads = torch.autograd.grad(cuda_out, inputs, upstream)

    rel_errors = [
        float(((a - b).abs().max() / b.abs().max().clamp_min(1e-7)).item())
        for a, b in zip((cuda_out, *cuda_grads), (ref_out, *ref_grads))
    ]
    if max(rel_errors) >= 1e-4:
        raise RuntimeError(f"Output or gradient mismatch: {rel_errors}")

    row = {"shape": list(shape), "relative_max_errors": rel_errors}
    for backward in (False, True):

        def run_once(backend):
            for tensor in inputs:
                tensor.grad = None
            with torch.set_grad_enabled(backward):
                out = circular_bind(*inputs, backend=backend)
                if backward:
                    (out * upstream).sum().backward()
            return out

        calls = {"torch": lambda: run_once("torch"), "cuda": lambda: run_once("cuda")}
        for fn in calls.values():
            for _ in range(8):
                fn()

        mode = "forward_backward" if backward else "forward"
        row[mode] = {"eager": measure_alternating(calls, repeats)}

        if use_graph:
            graphs = {}
            for name, fn in calls.items():
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        fn()
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    fn()
                graphs[name] = graph
            row[mode]["graph"] = measure_alternating({k: g.replay for k, g in graphs.items()}, repeats)

    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--no-graph", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("binding_benchmark.json"))
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for the RTX 5090 operator benchmark.")

    torch.manual_seed(77)
    report = {
        "gpu": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "profiles": [],
    }
    for shape in SHAPES:
        row = benchmark_shape(shape, use_graph=not args.no_graph, repeats=args.repeats)
        report["profiles"].append(row)
        print(shape, "max_err=", f"{max(row['relative_max_errors']):.2e}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
