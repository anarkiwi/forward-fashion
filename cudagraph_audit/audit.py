"""Dispatch by explicit capture contract."""

from .analysis import analyze_graph, _timing, _waits, _reduction, transitive_edges
from .model import load, topological_order


def _structural(data):
    if not isinstance(data.get("nodes"), list) or not all(
        isinstance(n, dict) for n in data["nodes"]
    ):
        raise ValueError("expected an array of nodes")
    nodes = []
    for node in data["nodes"]:
        if any(node.get(k) for k in ("reads", "writes", "may_write")):
            raise ValueError("structural mode excludes memory effects")
        nodes.append({"op": node.get("id"), "pure": False, **node})
    graph, _ = load({"buffers": {}, "outputs": [], **data, "nodes": nodes})
    order = topological_order(graph)
    waits = [x for x in order if graph.nodes[x]["info"].get("kind") == "wait"]
    advice = []
    if any(degree > 1 for _, degree in graph.in_degree):
        reduced = _reduction(graph, order, index=bool(waits))
        advice.extend(transitive_edges(graph, reduced))
        for site in waits:
            _waits(graph, site, advice)
    result = {
        "variant": data["variant"],
        "operations": len(nodes),
        "nodes": sum(n.get("count", 1) for n in nodes),
        "opaque": sorted(graph),
        "violations": [],
        "advice": advice,
    }
    _timing(graph, order, result)
    return result


def analyze(data, progress=False):
    """Audit a semantic or topology-only capture without inferring effects."""
    if not isinstance(data, dict):
        raise ValueError("expected a capture object")
    if data.get("mode") == "structural":
        result = _structural(data)
    else:
        graph, outputs = load(data)
        result = analyze_graph(graph, outputs, data["variant"], progress)
    result["mode"] = data.get("mode", "semantic")
    result["has_starts"] = "start_ns" in data["nodes"][0]
    result["gaps_available"] = result["has_starts"] and not any(
        i["rule"] == "timing-overlap" for i in result["advice"]
    )
    result["sources"] = {n["id"]: n["source"] for n in data["nodes"] if "source" in n}
    if "profile" in data:
        result["profile"] = data["profile"]
    return result


def reduce_capture(data, result):
    """Remove only edges with a remaining alternate path."""
    redundant = {
        tuple(f["sites"]) for f in result["advice"] if f["rule"] == "transitive-edge"
    }
    return dict(
        data,
        nodes=[
            dict(n, deps=[p for p in n["deps"] if (p, n["id"]) not in redundant])
            for n in data["nodes"]
        ],
    )
