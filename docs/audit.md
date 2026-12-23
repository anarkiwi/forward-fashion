# Forward Fashion capture format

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
  domain to report gaps in the union of their activity intervals. Use the optional [CUPTI adapter](../collector/README.md) or supply
  timings externally with verified site identity.

## Reading findings

`check` gates dead pure operations and unread byte ranges, including chains
whose consumers are dead. The parallel `overwritten_by` list gives the next
definite writer or null for end of lifetime. A repeat requires matching
operation, parameters, ordered inputs, reaching versions and a single
equally sized definite output. `available` requires a surviving result
ordered before the second site. The analyzer considers multiple matching producers and requires the result to survive every legal ordering. A repeat across branches may require a join.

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

## Structural capture

Use the adapter's `structural(graph)` method or provide topology directly.

```json
{
  "schema": 1, "variant": "pipeline", "mode": "structural",
  "nodes": [
    {"id":"a","deps":[]},
    {"id":"b","deps":["a"]},
    {"id":"c","deps":["a","b"]}
  ]
}
```

Only label a node `kind: "wait"` when it represents ordering alone.
Structural sites carry no analyzed memory effects. Use `advise` or `diff`
for this mode. Semantic `check` returns 2 for an entirely opaque capture.
An optional top-level `profile` object records replay provenance.
Each node may carry `"source":{"file":"src/op.cu","line":12}`.
Use repository-relative paths for source-linked SARIF results.

## Reports and transformations

* `advise --format html` renders the dependency graph and operation details.
  Select a site or filter by buffer, rule or name. Add `--baseline BASE` to
  compare graphs side by side. The highlighted path is one longest path.
* `reduce RUN > reduced.json` removes transitive edges from a copy of the
  capture. Every removed edge has a path in the reduced graph. This command
  leaves the live CUDA executable untouched. Reaudit after any further edit.
* `diff BASE CURRENT --format json` compares matching modes and variants.
  `changed` contains both versions of matching findings with changed evidence.
  Adjacent ranges merge for identity, so incidental byte partition boundaries
  do not invalidate policy keys. Refresh old keys containing split ranges.
* `check --baseline BASE CURRENT` exempts existing violations. Reviewed
  exceptions and baseline matches appear as external SARIF suppressions.
  Use stable site IDs and compare the same workload and launch configuration.

Optional policy settings precede the allow table.

```toml
fail_stale = true
fail_coverage_loss = true
fail_reuse_loss = true
max_gap_growth_ns = 0
max_span_growth_ns = 0
```

Only `fail_stale` and `require_complete` work without a baseline. Coverage
loss means a newly opaque site. Reuse loss means a repeated operation
previously had an available producer and now has none. Gap growth compares
the same endpoint pair and counts new gaps from zero. Span growth compares
modeled critical paths. Missing required timing data returns 2. Set tolerances
from workload variability before enforcing timing policies. Instrumentation
can affect replay timings. Validate speedups independently on unprofiled runs.

## Validation

Run `pytest -n auto --dist=worksteal --cov=cudagraph_audit` for offline
tests and follow the [GPU test instructions](../collector/README.md) for
capture and replay. Run `python -m benchmarks.scaling 128 1024 4096` from
the checkout for chain, fork and independent graph throughput in JSON lines.
Reachability uses integer bitsets with worst-case quadratic storage in bits.
Serialization scoring uses a shared topological sweep over crossing edges.

For CUPTI profiles identified by graph, executable and correlation IDs,
a recorded finish later than a dependent start produces a `timing-overlap`
diagnostic. Raw intervals and duration-based path estimates remain available.
The entire trace is excluded from gap analysis. Gap policies return exit 2.
Reversed start order or contradictory unprofiled timings invalidate the audit.

### Comparing analyzer performance

Run the same command in each checkout on an idle host.

```sh
mkdir -p build
python -m benchmarks.scaling 128 1024 --mode both --runs 5 > build/scaling.jsonl
```

Each case warms up once and checks every timed result against the warmup.
Compare median elapsed seconds for the same shape, mode and size. The timer
covers validation and analysis of in-memory captures. File I/O, CLI startup,
GPU collection and rendering are outside the measurement.
