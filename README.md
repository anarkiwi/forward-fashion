# forward-fashion

Audit a CUDA Graph for dead results, repeated operations, unnecessary ordering,
redundant waits and fusion opportunities. The offline CLI needs Python 3.11+
on Linux. Only capture requires a CUDA build and a GPU.

## Run

From this directory in a virtual environment:

```sh
pip install '.[test]'
pytest -n auto --dist=worksteal --cov=cudagraph_audit
mkdir -p build
nvcc -std=c++17 -arch=native collector/vector.cu -o build/vector
forward-fashion collect --out build/example -- build/vector
forward-fashion advise build/example --format json
forward-fashion check build/example
```

The example deliberately fails the last check with exit 1 for an unused copy.
Use the [C++ adapter](collector/README.md) to annotate an application.
Collection sets `CUDAGRAPH_AUDIT_OUT` to a fresh absolute path ending in
`graph.json` and runs the command directly. Each run holds one graph.
Offline commands accept the directory or the JSON file.
Use `forward-fashion diff BASE CURRENT` for matching variants.

## Capture format

A minimal single-operation graph:

```json
{
  "schema": 1, "variant": "float32",
  "buffers": {"src": 128, "dst": 128},
  "outputs": [["dst", 0, 128]],
  "nodes": [
    {"id": "scale", "op": "scale_f32", "kind": "kernel", "deps": [],
     "pure": true, "params": {"factor_bits": 1073741824},
     "reads": [["src", 0, 128]], "writes": [["dst", 0, 128]]}
  ]
}
```

* Give each allocation lifetime a unique name and size in bytes. Use the
  same name and offsets for aliases. Ranges are half-open. Include mapped
  host results, escaping allocations and state read in later replays in
  `outputs`. Omission means the value may be discarded after this replay.
* Each logical site has a unique `id`, operation identity `op`, predecessor
  IDs `deps` and an explicit `pure` flag. Optional `count` counts physical
  nodes. Optional `kind` is group, kernel, copy, set or wait. Dependencies
  must express ordinary completion. A pure wait represents only ordering,
  with empty read and write lists.
* Pure operations must be deterministic functions of `params` and ordered
  `reads`, with address-independent results and no unlisted effects.
  List definite writes in `writes` and potential writes in `may_write`.
  Include reads of initial contents for in-place computation. Each opaque
  operation (`pure: false`) must be ordered with all other sites. It protects
  preceding results and invalidates value reuse. Conflicting unordered
  accesses invalidate the report.
* Optional integer `duration_ns` values on every operation enable a fixed-cost
  longest-path model. Supply `start_ns` on every operation in the same clock
  domain to report gaps in the union of their activity intervals. Supply
  timings externally with verified site identity. The collector exports
  topology and effects only.

## Reading findings

`check` gates dead pure operations and unread byte ranges, including chains
whose consumers are dead. The parallel `overwritten_by` list gives the next
definite writer or null for end of lifetime. A repeat requires matching
operation, parameters, ordered inputs, reaching versions and a single
equally sized definite output. `available` requires a surviving result
ordered before the second site. A repeat across branches may require a join.

`advise` reports opportunities without failing for cost. For serialization,
remove one indicated edge and retain its `preserve` edges to maintain other
ordering. JSON `required_edges` gives the reduced graph of memory hazards and
opaque barriers. A transitive edge already has an alternate path. Each wait
is evaluated independently. Fusion bytes count single-consumer intermediate
ranges. Review kernel barriers, occupancy and competing traffic separately.
Timing estimates assume unchanged durations and unlimited parallelism.
An activity gap alone identifies neither a hardware stall nor its cause.

Use `check --policy policy.toml` to require complete coverage or document
exceptions. Copy the exact key printed by check into a TOML literal string.

```toml
require_complete = true

[allow]
'["vector","dead-operation","scratch",[["unused",0,256]]]' = 'Planted unused copy'
```

Exit 0 means no unallowed violations, 1 means violations, and 2 means
invalid input, collection failure or insufficient required coverage.
An entirely opaque graph fails check. Partial analysis lists opaque sites.
The analyzer relies on the adapter contracts. It cannot infer arbitrary
kernel effects, observe host reads or compare input bytes across replays.
