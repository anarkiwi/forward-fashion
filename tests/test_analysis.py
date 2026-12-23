"""Positive and negative cases for byte-range and dependency analysis."""

from itertools import permutations
import networkx as nx
import pytest

from cudagraph_audit import analyze


def node(site, deps="", reads="", writes="", **extra):
    def spans(names):
        return [[name, 0, 8] for name in names] if isinstance(names, str) else names

    return dict(
        {
            "id": site,
            "op": "add",
            "params": 0,
            "kind": "kernel",
            "pure": True,
            "deps": list(deps),
            "reads": spans(reads),
            "writes": spans(writes),
        },
        **extra,
    )


def run(*nodes, outputs="z"):
    return {
        "schema": 1,
        "variant": "test",
        "buffers": dict.fromkeys("xyz", 8),
        "outputs": [[name, 0, 8] for name in outputs],
        "nodes": list(nodes),
    }


def findings(data, rule):
    facts = analyze(data)
    return [
        item for item in facts["advice"] + facts["violations"] if item["rule"] == rule
    ]


def test_versions():
    first = node("a", reads="x", writes="y")
    last = node("c", "b", "x", "z")
    middle = node("b", "a", "y", "y")
    assert not findings(run(first, middle, last), "repeat")[0]["available"]
    middle = node("b", "a", "y", "z")
    assert findings(run(first, middle, last), "repeat")[0]["available"]
    assert not findings(run(first, middle, dict(last, params=1)), "repeat")
    assert not findings(run(first, node("b", "a", "x", "x"), last), "repeat")
    assert not findings(
        run(first, dict(middle, may_write=[["x", 4, 8]]), last), "repeat"
    )
    assert not findings(run(first, dict(middle, pure=False), last), "repeat")


def test_partial():
    first = node("a", writes="z")
    half = [["z", 0, 4]]
    assert findings(run(first, node("b", "a", writes=half)), "unread-write")[0][
        "ranges"
    ] == [("z", 0, 4)]
    assert not analyze(run(first, node("b", "a", may_write=half)))["violations"]
    assert not analyze(run(first, node("b", "a", "z", "z")))["violations"]


def test_dead_chain():
    graph = run(
        node("a", writes="x"), node("b", "a", "x", "y"), node("c", "b", writes="z")
    )
    assert [item["sites"] for item in findings(graph, "dead-operation")] == [
        ["b"],
        ["a"],
    ]
    graph["nodes"][2]["pure"] = False
    assert not analyze(graph)["violations"]


def test_fork():
    graph = run(
        node("a", writes="x"),
        node("b", "a", "x", "y"),
        node("c", "a", "x", "z"),
        outputs="yz",
    )
    assert not findings(graph, "fusion")
    graph["nodes"].pop(1)
    assert findings(graph, "fusion")[0]["bytes"] == 8
    graph["outputs"].append(["x", 0, 8])
    assert not findings(graph, "fusion")


def test_wait():
    entry = node("a", writes="x")
    wait = node("w", "a", kind="wait")
    assert not findings(run(entry, wait, node("c", "w", "x", "z")), "redundant-wait")
    graph = run(entry, wait, node("c", "wa", "x", "z"))
    assert findings(graph, "redundant-wait")[0]["sites"] == ["w"]
    assert findings(graph, "transitive-edge")[0]["path"] == ["a", "w", "c"]


def test_bypass():
    graph = run(
        node("a", writes="x", duration_ns=3),
        node("b", "a", writes="y", duration_ns=7),
        node("c", "b", "xy", "z", duration_ns=2),
    )
    result = analyze(graph)
    assert result["span_ns"] == 12
    assert result["required_span_ns"] == 9
    assert findings(graph, "serialization")[0]["preserve"] == [("a", "c")]


def test_schedules():
    nodes = [
        node("a", writes="x"),
        node("b", "a", "x", "y"),
        node("c", "b", "x", "z"),
        node("d", "c", writes="x"),
    ]
    required = nx.DiGraph(analyze(run(*nodes))["required_edges"])
    legal = set()
    for schedule in permutations("abcd"):
        env = {"x": "input"}
        for site in schedule:
            if site in "ad":
                env["x"] = site
            else:
                env[site] = env["x"]
        if env == {"x": "d", "b": "a", "c": "a"}:
            legal.add(schedule)
    assert set(map(tuple, nx.all_topological_sorts(required))) == legal


@pytest.mark.parametrize(
    "bad",
    [
        run(node("a"), node("a")),
        run(node("a", "b")),
        run(node("a", "a")),
        run(node("a", writes="q")),
        run(node("a", writes=[["x", 4, 10]])),
        run(node("a", writes="x"), node("b", reads="x")),
        run(node("a", writes="x"), node("b", writes="x")),
        run(node("a", pure=False), node("b")),
        run(node("a", kind="wait", reads="z")),
        run(node("a", writes="z", may_write=[["z", 1, 3]])),
        run(node("a", typo=True)),
        run(),
    ],
)
def test_invalid(bad):
    with pytest.raises(ValueError):
        analyze(bad)


def test_timing():
    graph = run(
        node("a", writes="x", start_ns=0, duration_ns=8),
        node("b", writes="y", start_ns=2, duration_ns=1),
        node("c", "ab", "xy", "z", start_ns=10, duration_ns=4),
    )
    assert findings(graph, "activity-gap") == [
        {"rule": "activity-gap", "sites": ["a", "c"], "gap_ns": 2}
    ]
    graph["nodes"][2]["start_ns"] = 5
    with pytest.raises(ValueError, match="contradicts"):
        analyze(graph)
    del graph["nodes"][2]["start_ns"]
    with pytest.raises(ValueError, match="incomplete"):
        analyze(graph)
