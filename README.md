# CUDA Graph Audit · forward-fashion

Audit a CUDA Graph for dead results, repeated operations, unnecessary ordering,
redundant waits and fusion opportunities. The offline CLI needs Python 3.11+
on Linux. Only capture requires a CUDA build and a GPU.

## Run

From this directory in a virtual environment:

```sh
pip install '.[test]'
mkdir -p build
nvcc -std=c++17 -arch=native collector/vector.cu -o build/vector
cudagraph-audit collect --out build/example -- build/vector
cudagraph-audit advise build/example --format json
cudagraph-audit check build/example
```

The example deliberately fails the last check with exit 1 for an unused copy.
Use the [C++ adapter](collector/README.md) to annotate an application.
Collection sets `CUDAGRAPH_AUDIT_OUT` to a fresh absolute path ending in
`graph.json` and runs the command directly. Each run holds one graph.
Offline commands accept the directory or the JSON file.
Use `cudagraph-audit diff BASE CURRENT` for matching variants.

## Reports and CI

```sh
cudagraph-audit advise CURRENT --baseline BASE --format html > report.html
cudagraph-audit check CURRENT --baseline BASE --policy policy.toml --format sarif > audit.sarif
cudagraph-audit reduce CURRENT > reduced.json
python -m benchmarks.scaling 128 1024 4096
```

| Capture | Required input | Analysis |
| --- | --- | --- |
| Structural | Node IDs and dependencies | Alternate paths and ordering-only waits |
| Semantic | Allocation ranges, effects and escaping results | Dead writes, reuse, ordering and fusion |
| Profiled | Either mode with correlated timings | Critical path and activity gaps |

See the [capture and policy reference](docs/audit.md) for assumptions, exit
codes and examples. Both `forward-fashion` and `cudagraph-audit` run the same CLI.
