# CUDA capture adapter

Use C++17, CUDA Toolkit 13 and nlohmann/json 3.11 or newer. The header
links against the CUDA runtime. From the tool directory, run the GPU test
with a fresh output path.

```sh
mkdir -p build
nvcc -std=c++17 -arch=native collector/vector.cu -o build/vector
CUDAGRAPH_AUDIT_OUT=build/vector.json build/vector
```

[The vector example](vector.cu) captures a fork and join, checks the
exported dependencies and replays the result. Look for repeated addition
and the unused scratch copy.

## Bind an application

1. Create one `cga::Capture audit` per capture. When `audit.enabled()`,
   set `variant(name)`, register each allocation lifetime with
   `buffer(name, bytes)` and declare each escaping result with
   `output({name, begin, end})`. Ranges are half-open byte offsets.
   Give aliases, including host and device views, the same allocation name.
2. Call `audit.mark(stream, site, op, reads, writes, params, may_write)`
   after each logical operation. Use stable, unique site IDs. Include
   ordered input ranges, definite writes and optional conditional writes.
   Include launch shape and scalar arguments in `params` if they can vary.
   Encode floating-point parameters by their exact bit patterns as integers.
3. A mark claims **all nodes added since the preceding mark** across the
   participating streams. Pass any active stream of this capture. The
   graph must be append-only and owned by one host thread. Only group
   operations with fully ordered boundaries. Each group edge must connect
   every internal sink of the producer to every internal root of the
   consumer. Empty marks disappear.
4. Use `audit.opaque(stream, site)` for unreviewed effects, external state,
   nondeterminism and library work with unknown contracts. A pure mark
   accepts kernel, copy and set nodes. The adapter trusts declared effects.
5. Call `audit.save(graph)` after ending capture. Unmarked trailing work
   becomes opaque. The adapter rejects nondefault CUDA edges and refuses
   to overwrite a file. Export one graph per invocation. Recapture after
   updates to graph parameters or topology.

Marking enumerates the graph at each boundary. Enable it during diagnostics
only. It adds no CUDA graph nodes or replay-time hooks.

Installing the Python package also installs the header under
`include/forward-fashion/capture.hpp` in the installation prefix.
