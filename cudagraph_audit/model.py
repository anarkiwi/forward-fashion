"""Validate a capture and partition allocation lifetimes at access boundaries."""

from bisect import bisect_left
from collections import defaultdict
from itertools import pairwise

import networkx as nx
from jsonschema import Draft202012Validator

_NAME = {"type": "string", "minLength": 1}
_NAT = {"type": "integer", "minimum": 0}
_RANGES = {
    "type": "array",
    "items": {
        "type": "array",
        "minItems": 3,
        "maxItems": 3,
        "prefixItems": [_NAME, _NAT, _NAT],
    },
}
_NODE = {
    "type": "object",
    "additionalProperties": False,
    "required": ["id", "deps", "op", "pure"],
    "properties": {
        "id": _NAME,
        "source": {
            "type": "object",
            "additionalProperties": False,
            "required": ["file", "line"],
            "properties": {"file": _NAME, "line": {"type": "integer", "minimum": 1}},
        },
        "op": _NAME,
        "pure": {"type": "boolean"},
        "kind": {"enum": ["group", "kernel", "copy", "set", "wait"]},
        "deps": {"type": "array", "items": _NAME, "uniqueItems": True},
        "reads": _RANGES,
        "writes": _RANGES,
        "may_write": _RANGES,
        "params": {},
        "start_ns": _NAT,
        "duration_ns": _NAT,
        "count": {"type": "integer", "minimum": 1},
    },
    "if": {"properties": {"pure": {"const": True}}},
    "then": {"required": ["reads", "writes", "params"]},
}
_SCHEMA = Draft202012Validator(
    {
        "type": "object",
        "additionalProperties": False,
        "required": ["schema", "variant", "buffers", "outputs", "nodes"],
        "properties": {
            "schema": {"const": 1},
            "variant": _NAME,
            "profile": {"type": "object"},
            "mode": {"enum": ["semantic", "structural"]},
            "buffers": {
                "type": "object",
                "propertyNames": _NAME,
                "additionalProperties": {"type": "integer", "minimum": 1},
            },
            "outputs": _RANGES,
            "nodes": {"type": "array", "minItems": 1, "items": _NODE},
        },
    }
)


def _partition(data):
    points = defaultdict(set)
    for ranges in [
        data["outputs"],
        *(
            node.get(mode, [])
            for node in data["nodes"]
            for mode in ("reads", "writes", "may_write")
        ),
    ]:
        for name, start, end in ranges:
            if not start < end <= data["buffers"].get(name, 0):
                raise ValueError(f"invalid range {name}[{start},{end})")
            points[name].update((start, end))
    return {name: sorted(bounds) for name, bounds in points.items()}


def _split(points, ranges):
    for name, start, end in ranges:
        bounds = points[name]
        for lo, hi in pairwise(
            bounds[bisect_left(bounds, start) : bisect_left(bounds, end) + 1]
        ):
            yield (name, lo, hi)


def load(data):
    """Construct an ordered graph with disjoint read/write atoms."""
    error = next(_SCHEMA.iter_errors(data), None)
    if error:
        raise ValueError(f"{error.json_path}: {error.message}")
    points = _partition(data)
    graph = nx.DiGraph(
        cupti={"graph_id", "exec_id", "correlation_id"}.issubset(
            data.get("profile", {})
        )
    )
    for node in data["nodes"]:
        site = node["id"]
        if site in graph:
            raise ValueError(f"duplicate site {site}")
        effects = {
            key: set(_split(points, node.get(key, [])))
            for key in ("reads", "writes", "may_write")
        }
        if node.get("kind") == "wait" and any(effects.values()):
            raise ValueError(f"wait with memory effects at {site}")
        if effects["writes"] & effects["may_write"]:
            raise ValueError(f"ambiguous writes at {site}")
        graph.add_node(site, **effects, info=node)
    for site, info in graph.nodes.data("info"):
        for dep in info["deps"]:
            if dep not in graph:
                raise ValueError(f"unknown dependency {dep}")
            graph.add_edge(dep, site)
    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError("cyclic graph")
    return graph, set(_split(points, data["outputs"]))
