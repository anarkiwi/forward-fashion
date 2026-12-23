"""Measure end-to-end offline auditing with python -m benchmarks.scaling."""

import argparse
from collections import Counter
from itertools import product
import json
from time import perf_counter

from tqdm import tqdm

from cudagraph_audit import analyze


def capture(shape, size):
    nodes = []
    for i in range(size):
        deps = []
        if i:
            if shape == "chain":
                deps = [str(i - 1)]
            elif shape == "fork":
                deps = [str((i - 1) // 2)]
        nodes.append(
            {
                "id": str(i),
                "op": "fill",
                "params": {},
                "kind": "kernel",
                "pure": True,
                "duration_ns": 1,
                "deps": deps,
                "reads": [],
                "writes": [["buf", i, i + 1]],
            }
        )
    return {
        "schema": 1,
        "variant": shape,
        "nodes": nodes,
        "buffers": {"buf": size},
        "outputs": [["buf", 0, size]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sizes", type=int, nargs="+")
    args = parser.parse_args()
    if min(args.sizes) < 1:
        parser.error("sizes must be positive")
    cases = list(product(("chain", "fork", "independent"), args.sizes))
    for shape, size in tqdm(cases, unit="graph"):
        data = capture(shape, size)
        start = perf_counter()
        result = analyze(data)
        seconds = perf_counter() - start
        print(
            json.dumps(
                {
                    "shape": shape,
                    "operations": size,
                    "seconds": seconds,
                    "operations_per_second": size / seconds,
                    "findings": Counter(x["rule"] for x in result["advice"]),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
