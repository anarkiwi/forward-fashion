"""Independent path and byte-level checks for semantic audits."""

from itertools import combinations, permutations, product

import networkx as nx

from cudagraph_audit import analyze


def _audit(nodes, buffers=None, outputs=None):
    return analyze(
        {
            "schema": 1,
            "variant": "oracle",
            "nodes": nodes,
            "buffers": buffers or {},
            "outputs": outputs or [],
        }
    )


def _node(site, deps="", **extra):
    return {
        "id": site,
        "deps": list(deps),
        "op": "fill",
        "params": {},
        "pure": True,
        "reads": [],
        **extra,
    }


def test_branch_repeats():
    for producer, branch, consumer in permutations("abc"):
        nodes = [
            _node(producer, writes=[["x", 0, 2]]),
            _node(branch, writes=[["y", 0, 2]]),
            _node(consumer, producer, writes=[["z", 0, 2]]),
        ]
        report = _audit(nodes, dict.fromkeys("xyz", 2))
        assert [
            item["sites"]
            for item in report["advice"]
            if item["rule"] == "repeat" and item["available"]
        ] == [[producer, consumer]]
        nodes.append(_node("w", producer, writes=[["x", 0, 1]]))
        report = _audit(nodes, dict.fromkeys("xyz", 2))
        assert not any(item.get("available") for item in report["advice"])


def test_wait_descendants():
    nodes = [
        _node("a", writes=[]),
        _node("w", "a", kind="wait", writes=[]),
        _node("b", "w", writes=[]),
        _node("c", "bw", writes=[]),
    ]
    assert not any(item["rule"] == "redundant-wait" for item in _audit(nodes)["advice"])


def _longest(graph, costs):
    return max(
        sum(costs[x] for x in path)
        for x in graph
        for path in nx.all_simple_paths(graph, x, set(graph))
    )


def test_all_four_vertex_dags():
    costs = dict(zip("abcd", (2, 0, 5, 3)))
    edges = list(combinations(costs, 2))
    for choice in product((True, False), repeat=len(edges)):
        graph = nx.DiGraph()
        graph.add_nodes_from(costs)
        graph.add_edges_from(e for e, keep in zip(edges, choice) if keep)
        nodes = [
            _node(x, graph.predecessors(x), duration_ns=t, writes=[])
            for x, t in costs.items()
        ]
        report = _audit(nodes)
        assert report["span_ns"] == _longest(graph, costs)
        candidates = [i for i in report["advice"] if i["rule"] == "serialization"]
        assert {tuple(i["sites"]) for i in candidates} == set(
            nx.transitive_reduction(graph).edges
        )
        closure = set(nx.transitive_closure_dag(graph).edges)
        for item in candidates:
            edge = tuple(item["sites"])
            new = graph.copy()
            new.remove_edge(*edge)
            new.add_edges_from(item["preserve"])
            assert set(nx.transitive_closure_dag(new).edges) == closure - {edge}
            assert report["span_ns"] - item["path_reduction_ns"] == _longest(new, costs)


def _byte_dependencies(nodes):
    """Propagate contributing writes forward through a two-byte memory."""
    memory = [set(), set()]
    writes = set()
    for node in nodes:
        inputs = set()
        for _, begin, end in node["reads"]:
            inputs.update(*memory[begin:end])
        for _, begin, end in node["writes"]:
            for offset in range(begin, end):
                write = (node["id"], offset)
                memory[offset] = inputs | {write}
                writes.add(write)
    return writes - memory[0]


def test_byte_liveness():
    for operations in product(((0, 1), (0, 2), (1, 2)), repeat=3):
        nodes = []
        for site, (start, end) in zip("abc", operations):
            node = _node(
                site,
                [nodes[-1]["id"]] if nodes else [],
                writes=[["x", start, end]],
                kind="kernel",
                duration_ns=1,
            )
            if site == "b":
                node["reads"] = [["x", 1, 2]]
            nodes.append(node)
        report = _audit(nodes, {"x": 2}, [["x", 0, 1]])
        dead = {
            (item["sites"][0], i)
            for item in report["violations"]
            for _, start, end in item["ranges"]
            for i in range(start, end)
        }
        assert dead == _byte_dependencies(nodes)
        for item in report["advice"]:
            if item["rule"] == "fusion":
                assert item["on_critical_path"] and item["checks"]
