"""Reaching definitions, liveness and scheduling advice for a single replay."""

from collections import defaultdict
import json

import networkx as nx
from tqdm import tqdm

from .model import load


def _finding(rule, sites, **evidence):
    return {"rule": rule, "sites": list(sites), **evidence}


def _epochs(graph, order):
    """Opaque operations must be ordered with the entire visible state."""
    epoch = []
    barrier = None
    for site in order:
        if graph.nodes[site]["info"]["pure"]:
            epoch.append(site)
        else:
            yield epoch, barrier, site
            epoch = []
            barrier = site
    yield epoch, barrier, None


def _signature(node, versions):
    info = node["info"]
    if not node["writes"] or node["may_write"] or node["writes"] & node["reads"]:
        return None
    inputs = tuple((atom, versions.get(atom)) for atom in sorted(node["reads"]))
    layout = tuple((end - start) for _, start, end in info["writes"])
    if len(layout) > 1:
        return None
    params = json.dumps(
        [info.get("kind", "group"), info["op"], info["params"], info["reads"]],
        sort_keys=True,
    )
    return params, inputs, layout


def _repeat(graph, site, writers, computed, advice):
    node = graph.nodes[site]
    key = _signature(node, writers)
    if key is not None:
        previous = computed.get(key)
        if previous:
            available = nx.has_path(graph, previous, site) and all(
                writers.get(a) == previous for a in graph.nodes[previous]["writes"]
            )
            advice.append(
                _finding(
                    "repeat",
                    (previous, site),
                    available=available,
                    inputs=node["info"]["reads"],
                    op=node["info"]["op"],
                )
            )
        computed[key] = site


def _forward(graph, epoch, required, advice, visible):
    writers = {}
    readers = defaultdict(set)
    computed = {}
    consumers = defaultdict(set)
    for site in epoch:
        node = graph.nodes[site]
        _repeat(graph, site, writers, computed, advice)
        changes = node["writes"] | node["may_write"]
        for atom in node["reads"] | changes:
            producer = writers.get(atom)
            if producer:
                required.add_edge(producer, site)
                if atom in node["reads"] or atom in node["may_write"]:
                    consumers[producer, atom].add(site)
            if atom in changes:
                required.add_edges_from(
                    (reader, site) for reader in readers.pop(atom, ())
                )
                writers[atom] = site
            else:
                readers[atom].add(site)
    for atom, producer in writers.items():
        if atom in visible:
            consumers[producer, atom].add(None)
    return consumers


def _liveness(graph, epoch, outputs, violations):
    live = set(outputs)
    overwrite = {}
    for site in reversed(epoch):
        node = graph.nodes[site]
        dead = node["writes"] - live
        whole = dead == node["writes"] and not node["may_write"]
        if dead:
            violations.append(
                _finding(
                    "dead-operation" if whole else "unread-write",
                    [site],
                    ranges=sorted(dead),
                    overwritten_by=[overwrite.get(a) for a in sorted(dead)],
                )
            )
        overwrite.update(dict.fromkeys(node["writes"], site))
        if dead and whole:
            continue
        live.difference_update(node["writes"])
        live.update(node["reads"])


def _span(graph, order):
    ends = {}
    for site in order:
        start = max((ends[p] for p in graph.predecessors(site)), default=0)
        ends[site] = start + graph.nodes[site]["info"]["duration_ns"]
    return max(ends.values(), default=0)


def _waits(graph, site, advice):
    """Test whether the consumers already wait for the same predecessors."""
    parents = list(graph.predecessors(site))
    children = list(graph.successors(site))
    if not parents or not children:
        return
    bypass = nx.restricted_view(graph, [site], [])
    if all(nx.has_path(bypass, p, c) for p in parents for c in children):
        advice.append(
            _finding("redundant-wait", [site], parents=parents, children=children)
        )


def _schedule(graph, required, consumers, outputs, advice):
    reduced = nx.transitive_reduction(graph)
    for parent, child in sorted(set(graph.edges) - set(reduced.edges)):
        advice.append(
            _finding(
                "transitive-edge",
                [parent, child],
                path=nx.shortest_path(reduced, parent, child),
            )
        )
    for parent, child in sorted(reduced.edges):
        left, right = graph.nodes[parent], graph.nodes[child]
        if "wait" in (left["info"].get("kind"), right["info"].get("kind")):
            continue
        if not required.has_edge(parent, child):
            bypass = [(p, child) for p in reduced.predecessors(parent)]
            bypass.extend((parent, c) for c in reduced.successors(child))
            advice.append(
                _finding("serialization", [parent, child], preserve=sorted(bypass))
            )
        elif left["info"].get("kind") == right["info"].get("kind") == "kernel":
            private = {
                a
                for a in left["writes"] & right["reads"] - outputs
                if consumers[parent, a] == {child}
            }
            if private:
                advice.append(
                    _finding(
                        "fusion",
                        [parent, child],
                        ranges=sorted(private),
                        bytes=sum(end - start for _, start, end in private),
                    )
                )
    for site, info in graph.nodes.data("info"):
        if info.get("kind") == "wait" and info["pure"]:
            _waits(graph, site, advice)


def _check_order(graph, required, order):
    ancestors = {}
    for i, site in enumerate(order):
        bits = 0
        for parent in graph.predecessors(site):
            bits |= ancestors[parent]
        for parent in required.predecessors(site):
            if ancestors[parent] & ~bits:
                raise ValueError(f"unordered conflict {parent} and {site}")
        ancestors[site] = bits | (1 << i)


def analyze(data, progress=False):
    """Return policy-independent facts. Inconsistent effects invalidate the audit."""
    graph, outputs = load(data)
    order = list(nx.lexicographical_topological_sort(graph))
    required = nx.create_empty_copy(graph)
    advice = []
    violations = []
    consumers = {}
    with tqdm(total=len(order), unit="op", disable=not progress) as meter:
        for epoch, before, after in _epochs(graph, order):
            if before:
                required.add_edges_from(
                    (before, x) for x in epoch or ([after] if after else [])
                )
            if after:
                required.add_edges_from((x, after) for x in epoch)
            visible = (
                outputs
                if after is None
                else set().union(*(graph.nodes[x]["writes"] for x in epoch))
            )
            consumers.update(_forward(graph, epoch, required, advice, visible))
            _liveness(graph, epoch, visible, violations)
            meter.update(len(epoch) + int(bool(after)))
    _check_order(graph, required, order)
    _schedule(graph, required, consumers, outputs, advice)
    return _report(
        graph,
        order,
        required,
        {"variant": data["variant"], "violations": violations, "advice": advice},
    )


def _report(graph, order, required, result):
    info = list(graph.nodes.data("info"))
    result.update(
        {
            "operations": len(order),
            "nodes": sum(n.get("count", 1) for _, n in info),
            "opaque": [s for s, n in info if not n["pure"]],
            "required_edges": sorted(nx.transitive_reduction(required).edges),
        }
    )
    timed = sum("duration_ns" in n for _, n in info)
    starts = sum("start_ns" in n for _, n in info)
    if timed not in (0, len(order)) or starts not in (0, timed):
        raise ValueError("incomplete operation timing")
    if starts:
        _gaps(graph, result["advice"])
    if timed:
        result.update(
            span_ns=_span(graph, order), required_span_ns=_span(required, order)
        )
        for item in result["advice"]:
            if item["rule"] == "serialization":
                proposed = graph.copy()
                proposed.remove_edge(*item["sites"])
                proposed.add_edges_from(item["preserve"])
                item["path_reduction_ns"] = result["span_ns"] - _span(proposed, order)
        result["advice"].sort(key=lambda i: -i.get("path_reduction_ns", 0))
    return result


def _gaps(graph, advice):
    info = nx.get_node_attributes(graph, "info")
    ends = {site: n["start_ns"] + n["duration_ns"] for site, n in info.items()}
    for parent, child in graph.edges:
        if ends[parent] > info[child]["start_ns"]:
            raise ValueError(f"timing contradicts {parent} -> {child}")
    last = None
    for site in sorted(graph, key=lambda s: (info[s]["start_ns"], s)):
        start = info[site]["start_ns"]
        if last and start > ends[last]:
            advice.append(
                _finding("activity-gap", [last, site], gap_ns=start - ends[last])
            )
        if not last or ends[site] > ends[last]:
            last = site
