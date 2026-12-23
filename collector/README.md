# Forward Fashion CUDA capture adapter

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

For a single new node at the stream frontier, marking checks the node
count and claims the frontier directly. Other changes require enumeration.
Use marks during diagnostics only. They add no replay hooks or graph nodes.

Use `audit.copy(stream, site, source, destination)` for an equal-size
contiguous memcpy and `audit.fill(stream, site, destination, byte)` for
a contiguous byte memset. Both trust the ranges. The final optional argument
of `mark` accepts `{{"file", __FILE__}, {"line", __LINE__}}`.

## Structural export

Call `audit.structural(graph)` on a fresh capture after graph construction,
then `audit.save(graph)`. Each physical node gets a graph-local ID. Check ID
stability before comparing builds. CUDA empty nodes are ordering-only waits.
External event waits remain opaque. Only ordinary completion edges are
supported.

## CUPTI profiling

Build the optional adapter with CUDA 13.2 and matching CUPTI headers and
library. Use fresh output paths. The vector test compares replay results
before and after deleting the scratch copy. Set `CGA_STRUCTURAL_OUT` to
also exercise topology export.

```sh
nvcc -std=c++17 -arch=native -DCGA_PROFILE collector/vector.cu -lcupti -o build/profile
CGA_STRUCTURAL_OUT=build/topology.json CUDAGRAPH_AUDIT_OUT=build/profile.json build/profile
forward-fashion advise build/profile.json
```

Include `timing.hpp`, create a single `cga::Replay replay` and call
`replay.begin()` before CUDA initialization. Use a dedicated process with
exclusive CUPTI access. Replace `audit.save(graph)` with
`replay.save(audit, graph, stream)`. This instantiates, launches and
synchronizes the graph, including all its side effects. Each export
requires a fresh capture and runs a separate replay.

Profiles require one kernel, copy or memset activity per site. The adapter
maps cloned nodes to their originals, checks the executable graph ID and
launch correlation ID, and rejects missing or ambiguous timing. The
`profile` object records `graph_id`, `exec_id` and `correlation_id`.
Profiling can perturb execution. Confirm performance independently.

The Python package installs both headers under `include/forward-fashion/`.
