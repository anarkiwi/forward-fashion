"""Reaching definitions, liveness and scheduling advice for a single replay."""

from collections import defaultdict
import heapq
import json

import networkx as nx
from tqdm import tqdm

from .model import topological_order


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


def _available(graph, order, site, mask):
    """Require the result to survive until site in every legal execution."""
    candidates = mask & graph.nodes[site]["ancestors"]
    while candidates:
        producer = order[candidates.bit_length() - 1]
        node = graph.nodes[producer]
        if all(
            graph.nodes[change]["ancestors"] & graph.nodes[site]["bit"]
            for change in node["clobbers"]
        ):
            return producer
        candidates ^= node["bit"]
    return None


def _repeats(graph, order, epoch, advice):
    computed = defaultdict(int)
    live = 0
    for site in epoch:
        node = graph.nodes[site]
        key = node.pop("signature")
        mask = computed[key] if key is not None else 0
        if mask:
            producer = _available(graph, order, site, mask & live)
            advice.append(
                _finding(
                    "repeat",
                    (producer or order[mask.bit_length() - 1], site),
                    available=producer is not None,
                    inputs=node["info"]["reads"],
                    op=node["info"]["op"],
                )
            )
        if key is not None:
            computed[key] |= node["bit"]
        live = (live & ~node["invalidate"]) | node["bit"]


def _forward(graph, epoch, required, visible):
    writers = {}
    readers = defaultdict(set)
    consumers = defaultdict(set)
    for site in epoch:
        node = graph.nodes[site]
        node.update(signature=_signature(node, writers), invalidate=0, clobbers=set())
        changes = node["writes"] | node["may_write"]
        for atom in node["reads"] | changes:
            producer = writers.get(atom)
            if producer:
                required.add_edge(producer, site)
                if atom in changes:
                    graph.nodes[producer]["clobbers"].add(site)
                    node["invalidate"] |= graph.nodes[producer]["bit"]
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


def _ends(graph, order):
    ends = {}
    for site in order:
        start = max((ends[p] for p in graph.predecessors(site)), default=0)
        ends[site] = start + graph.nodes[site]["info"]["duration_ns"]
    return ends


def _span(graph, order):
    return max(_ends(graph, order).values(), default=0)


def _excluding(graph, order, ends):
    """Longest chains omitting each vertex, allowing bypass through that vertex."""
    tails = _ends(graph.reverse(copy=False), reversed(order))
    index = {site: i for i, site in enumerate(order)}
    crossing = [(-tails[x], index[x]) for x in order]
    heapq.heapify(crossing)
    prefix = 0
    for i, site in enumerate(order):
        while crossing and crossing[0][1] <= i:
            heapq.heappop(crossing)
        bypass = ends[site] + tails[site] - 2 * graph.nodes[site]["info"]["duration_ns"]
        yield site, max(prefix, bypass, -crossing[0][0] if crossing else 0)
        prefix = max(prefix, ends[site])
        for child in graph.successors(site):
            if index[child] > i + 1:
                heapq.heappush(crossing, (-ends[site] - tails[child], index[child]))


def _waits(graph, site, advice):
    """Test whether the consumers already wait for the same predecessors."""
    parents = sorted(graph.predecessors(site))
    children = sorted(graph.successors(site))
    if not parents or not children:
        return
    wanted = sum(graph.nodes[p]["bit"] for p in parents)
    for child in children:
        bypass = 0
        pending = list(graph.predecessors(child))
        seen = {site}
        while pending:
            via = pending.pop()
            if via in seen:
                continue
            seen.add(via)
            ancestors = graph.nodes[via]["ancestors"]
            if ancestors & graph.nodes[site]["bit"]:
                pending.extend(graph.predecessors(via))
            else:
                bypass |= ancestors
        if wanted & ~bypass:
            return
    advice.append(
        _finding("redundant-wait", [site], parents=parents, children=children)
    )


def transitive_edges(graph, reduced):
    if graph.number_of_edges() == reduced.number_of_edges():
        return
    for parent, child in sorted(
        edge for edge in graph.edges if not reduced.has_edge(*edge)
    ):
        yield _finding(
            "transitive-edge",
            [parent, child],
            path=nx.shortest_path(reduced, parent, child),
        )


def _schedule(graph, reduced, required, consumers, advice):
    advice.extend(transitive_edges(graph, reduced))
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
                for a in left["writes"] & right["reads"]
                if consumers[parent, a] == {child}
            }
            if private:
                advice.append(
                    _finding(
                        "fusion",
                        [parent, child],
                        ranges=sorted(private),
                        checks=[
                            "launch compatibility",
                            "cross-block synchronization",
                            "register and shared-memory usage",
                        ],
                        other_consumers=sorted(
                            {
                                c
                                for a in left["writes"]
                                for c in consumers[parent, a]
                                if c and c != child
                            }
                        ),
                        escaping=any(
                            None in consumers[parent, a] for a in left["writes"]
                        ),
                        bytes=sum(end - start for _, start, end in private),
                    )
                )
    for site, info in graph.nodes.data("info"):
        if info.get("kind") == "wait" and info["pure"]:
            _waits(graph, site, advice)


def _reduction(graph, order, index=False):
    """Visit parents in reverse topological order, skipping covered ancestors."""
    ancestors = {}
    reduced = nx.DiGraph()
    reduced.add_nodes_from(order)
    for i, site in enumerate(order):
        bits = 0
        for parent in sorted(graph.predecessors(site), key=ancestors.get, reverse=True):
            if ancestors[parent] & ~bits:
                reduced.add_edge(parent, site)
                bits |= ancestors[parent]
        ancestors[site] = bits | (1 << i)
        if index:
            graph.nodes[site].update(ancestors=ancestors[site], bit=1 << i)
    return reduced


def _check_order(graph, required):
    for parent, site in required.edges:
        if not graph.nodes[site]["ancestors"] & graph.nodes[parent]["bit"]:
            raise ValueError(f"unordered conflict {parent} and {site}")


def analyze_graph(graph, outputs, variant, progress=False):
    order = topological_order(graph)
    reduced = _reduction(graph, order, index=True)
    required = nx.DiGraph()
    required.add_nodes_from((x, {"info": graph.nodes[x]["info"]}) for x in order)
    advice = []
    violations = []
    consumers = defaultdict(set)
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
            consumers.update(_forward(graph, epoch, required, visible))
            _repeats(graph, order, epoch, advice)
            _liveness(graph, epoch, visible, violations)
            meter.update(len(epoch) + int(bool(after)))
    _check_order(graph, required)
    _schedule(graph, reduced, required, consumers, advice)
    return _report(
        graph,
        order,
        required,
        {"variant": variant, "violations": violations, "advice": advice},
    )


def _report(graph, order, required, result):
    info = list(graph.nodes.data("info"))
    result.update(
        {
            "operations": len(order),
            "nodes": sum(n.get("count", 1) for _, n in info),
            "opaque": [s for s, n in info if not n["pure"]],
            "required_edges": sorted(_reduction(required, order).edges),
        }
    )
    _timing(graph, order, result)
    if "span_ns" in result:
        result["required_span_ns"] = _span(required, order)
    return result


def _timing(graph, order, result):
    info = list(graph.nodes.data("info"))
    timed = sum("duration_ns" in n for _, n in info)
    starts = sum("start_ns" in n for _, n in info)
    if timed not in (0, len(order)) or starts not in (0, timed):
        raise ValueError("incomplete operation timing")
    if starts:
        _gaps(graph, result["advice"])
    if timed:
        ends = _ends(graph, order)
        last = max(ends, key=ends.get)
        result["span_ns"] = ends[last]
        path = []
        while last is not None:
            path.append(last)
            last = max(graph.predecessors(last), key=ends.get, default=None)
        result["critical_path"] = path[::-1]
        _score(graph, order, ends, result)


def _score(graph, order, ends, result):
    critical = set(zip(result["critical_path"], result["critical_path"][1:]))
    excluding = None
    for item in result["advice"]:
        edge = tuple(item["sites"])
        if item["rule"] == "fusion":
            item["on_critical_path"] = edge in critical
        if item["rule"] == "serialization":
            item["path_reduction_ns"] = 0
            if edge in critical:
                if excluding is None:
                    excluding = dict(_excluding(graph, order, ends))
                # Preserving all other comparisons leaves paths omitting either endpoint.
                item["path_reduction_ns"] = result["span_ns"] - max(
                    excluding[x] for x in edge
                )
    result["advice"].sort(key=lambda i: -i.get("path_reduction_ns", 0))


def _gaps(graph, advice):
    info = nx.get_node_attributes(graph, "info")
    ends = {site: n["start_ns"] + n["duration_ns"] for site, n in info.items()}
    conflicts = []
    for parent, child in graph.edges:
        start = info[child]["start_ns"]
        if ends[parent] > start:
            if not graph.graph["cupti"] or info[parent]["start_ns"] > start:
                raise ValueError(f"timing contradicts {parent} -> {child}")
            conflicts.append(
                _finding(
                    "timing-overlap", (parent, child), overlap_ns=ends[parent] - start
                )
            )
    if conflicts:
        advice.extend(conflicts)
        return
    last = None
    for site in sorted(graph, key=lambda s: (info[s]["start_ns"], s)):
        start = info[site]["start_ns"]
        if last and start > ends[last]:
            advice.append(
                _finding("activity-gap", [last, site], gap_ns=start - ends[last])
            )
        if not last or ends[site] > ends[last]:
            last = site
