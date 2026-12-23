"""Measure median offline audit latency across graph shapes and capture modes."""

import argparse
from collections import Counter
from itertools import product
import json
from statistics import median
from time import perf_counter

from tqdm import tqdm

from cudagraph_audit import analyze


def capture(shape, size, mode="semantic"):
    nodes = []
    for i in range(size):
        deps = []
        if i:
            if shape == "chain":
                deps = [str(i - 1)]
            elif shape == "fork":
                deps = [str((i - 1) // 2)]
        node = {"id": str(i), "kind": "kernel", "duration_ns": 1, "deps": deps}
        if mode == "semantic":
            node.update(
                op="fill", params={}, pure=True, reads=[], writes=[["buf", i, i + 1]]
            )
        nodes.append(node)
    data = {"schema": 1, "variant": shape, "mode": mode, "nodes": nodes}
    if mode == "semantic":
        data.update(buffers={"buf": size}, outputs=[["buf", 0, size]])
    return data


def measure(data, runs, meter):
    """Time analyze only, validating every result against an untimed warmup."""
    expected = analyze(data)
    samples = []
    for _ in range(runs):
        start = perf_counter()
        result = analyze(data)
        samples.append(perf_counter() - start)
        if result != expected:
            raise RuntimeError("inconsistent audit results across repetitions")
        del result
        meter.update()
    seconds = median(samples)
    return {
        "shape": data["variant"],
        "mode": data["mode"],
        "operations": len(data["nodes"]),
        "samples_s": samples,
        "median_s": seconds,
        "operations_per_second": len(data["nodes"]) / seconds,
        "findings": Counter(x["rule"] for x in expected["advice"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sizes", type=int, nargs="+")
    parser.add_argument(
        "--runs",
        type=int,
        default=5,
        help="timed repetitions after one warmup per case (default 5)",
    )
    parser.add_argument(
        "--mode", choices=("semantic", "structural", "both"), default="both"
    )
    args = parser.parse_args()
    if min(args.sizes) < 1 or args.runs < 1:
        parser.error("sizes and runs must be positive")
    modes = ("semantic", "structural") if args.mode == "both" else (args.mode,)
    cases = list(product(("chain", "fork", "independent"), args.sizes, modes))
    with tqdm(total=len(cases) * args.runs, unit="audit") as meter:
        for shape, size, mode in cases:
            meter.set_description(f"{shape} {size} {mode}")
            print(
                json.dumps(measure(capture(shape, size, mode), args.runs, meter)),
                flush=True,
            )


if __name__ == "__main__":
    main()
