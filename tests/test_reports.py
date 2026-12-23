"""Regression policies and user-facing exports."""

import json
import pytest
from cudagraph_audit import analyze
from cudagraph_audit.cli import main
from cudagraph_audit.policy import diff, check


def capture(gap=10):
    return {
        "schema": 1,
        "variant": "gpu",
        "outputs": [],
        "buffers": {"x": 8},
        "nodes": [
            {
                "id": site,
                "op": "fill",
                "pure": True,
                "deps": [],
                "reads": [],
                "writes": [["x", 0, 8]] if site == "a" else [],
                "params": {},
                "source": {"file": "src/test.cu", "line": 7},
                "start_ns": start,
                "duration_ns": 10,
            }
            for site, start in [("a", 0), ("b", 10 + gap)]
        ],
    }


def test_evidence(tmp_path, capsys):
    paths = [tmp_path / name for name in ("base", "current")]
    for path, gap in zip(paths, (10, 10000)):
        path.write_text(json.dumps(capture(gap)), encoding="utf8")
    base, current = map(str, paths)
    assert main(["diff", base, current, "--format", "json"]) == 0
    changes = json.loads(capsys.readouterr().out)
    assert not changes["added"] and not changes["removed"]
    (change,) = changes["changed"]
    assert change["before"]["gap_ns"] == 10 and change["after"]["gap_ns"] == 10000
    args = ["check", current, "--baseline", base]
    assert main(args) == 0
    capsys.readouterr()
    policy = tmp_path / "policy.toml"
    policy.write_text("max_gap_growth_ns=0", encoding="utf8")
    assert main(args + ["--policy", str(policy), "--format", "sarif"]) == 1
    results = json.loads(capsys.readouterr().out)["runs"][0]["results"]
    assert results[0]["suppressions"]
    assert results[0]["locations"][0]["physicalLocation"]["region"]["startLine"] == 7
    assert results[-1]["ruleId"] == "regression"
    assert main(["advise", current, "--baseline", base, "--format", "html"]) == 0
    page = capsys.readouterr().out
    assert "Baseline" in page and "Current" in page and page.count("<svg") == 2


def test_topology(tmp_path, capsys):
    data = {
        "schema": 1,
        "variant": "v",
        "mode": "structural",
        "profile": {"exec_id": 3},
        "nodes": [
            {"id": "<script>", "deps": []},
            {"id": "b", "deps": ["<script>"]},
            {"id": "c", "deps": ["b", "<script>"]},
        ],
    }
    path = tmp_path / "graph.json"
    path.write_text(json.dumps(data), encoding="utf8")
    assert main(["advise", str(path), "--format", "html"]) == 0
    assert "&lt;script&gt;" in capsys.readouterr().out
    assert main(["reduce", str(path)]) == 0
    reduced = json.loads(capsys.readouterr().out)
    assert reduced["nodes"][2]["deps"] == ["b"]
    assert not analyze(reduced)["advice"]
    assert main(["check", str(path)]) == 2
    with pytest.raises(ValueError):
        analyze(dict(data, nodes=[{"reads": [["x", 0, 4]]}]))
    with pytest.raises(ValueError):
        analyze(dict(data, nodes=42))


def test_partition():
    data = capture()
    old = analyze(data)
    data["nodes"][0]["writes"] = [["x", 0, 3], ["x", 3, 8]]
    comparison = diff(old, analyze(data))
    assert not any(comparison[k] for k in ("added", "removed", "changed"))


def test_policy(tmp_path):
    path = tmp_path / "rules"
    base = analyze(capture())
    for policy in (
        "max_gap_growth_ns=true",
        "unknown=true",
        "fail_stale=1",
        "max_span_growth_ns=1",
    ):
        path.write_text(policy, encoding="utf8")
        with pytest.raises(ValueError):
            check(base, path, None)
    data = capture()
    data["nodes"][1].update(deps=["a"], pure=False)
    path.write_text("fail_coverage_loss=true\nmax_span_growth_ns=0", encoding="utf8")
    result = analyze(data)
    assert check(result, path, analyze(capture())) == 1
    assert result["regressions"] == ["coverage-loss", "span-growth"]
    path.write_text("fail_stale=true\n[allow]\nold='removed'", encoding="utf8")
    assert check(analyze(capture()), path, analyze(capture())) == 1


def test_reuse_policy(tmp_path):
    data = capture()
    data["buffers"]["y"] = 8
    data["outputs"] = [["x", 0, 8], ["y", 0, 8]]
    consumer = data["nodes"][1]
    consumer.update(deps=["a"], writes=[["y", 0, 8]])
    base = analyze(data)
    consumer["deps"] = []
    result = analyze(data)
    path = tmp_path / "reuse.toml"
    path.write_text("fail_reuse_loss=true", encoding="utf8")
    assert check(result, path, base) == 1
    assert json.loads(result["regressions"][0])[1:4] == ["repeat", "a", "b"]
    for node in data["nodes"]:
        del node["start_ns"]
        del node["duration_ns"]
    for metric in ("span", "gap"):
        path.write_text(f"max_{metric}_growth_ns=0", encoding="utf8")
        with pytest.raises(ValueError, match="requires"):
            check(analyze(data), path, base)


def test_profile_overlap(tmp_path):
    data = capture()
    data["profile"] = {"graph_id": 1, "exec_id": 2, "correlation_id": 3}
    data["nodes"][1].update(deps=["a"], start_ns=9)
    data["nodes"].append(dict(data["nodes"][1], id="c", start_ns=100))
    result = analyze(data)
    assert result["span_ns"] == 20 and not result["gaps_available"]
    assert [
        item
        for item in result["advice"]
        if item["rule"].startswith(("timing", "activity"))
    ] == [{"rule": "timing-overlap", "sites": ["a", "b"], "overlap_ns": 1}]
    path = tmp_path / "policy.toml"
    path.write_text("max_gap_growth_ns=0", encoding="utf8")
    with pytest.raises(ValueError, match="consistent timestamps"):
        check(result, path, analyze(capture()))
    data["nodes"][0]["start_ns"] = 10
    with pytest.raises(ValueError, match="contradicts"):
        analyze(data)


def test_recheck_removes_baseline_suppression():
    result = analyze(capture())
    assert check(result, None, analyze(capture())) == 0
    assert check(result, None, None) == 1
    assert "reason" not in result["violations"][0]
    with pytest.raises(ValueError, match="incompatible"):
        check(result, None, analyze(dict(capture(), variant="different")))


def test_structural_wait_and_order():
    data = {
        "schema": 1,
        "variant": "fork",
        "mode": "structural",
        "nodes": [
            {"id": "b", "deps": []},
            {"id": "a", "deps": []},
            {"id": "w", "kind": "wait", "deps": ["b", "a"]},
            {"id": "x", "deps": ["w", "a", "b"]},
        ],
    }
    advice = analyze(data)["advice"]
    assert {
        "rule": "redundant-wait",
        "sites": ["w"],
        "parents": ["a", "b"],
        "children": ["x"],
    } in advice
    data["nodes"][2]["deps"].reverse()
    assert analyze(data)["advice"] == advice
    data["nodes"][1]["deps"] = ["x"]
    with pytest.raises(ValueError, match="cyclic graph"):
        analyze(data)


@pytest.mark.parametrize(
    "field,value",
    [
        ("writes", [["x", 0, -1]]),
        ("pure", 1),
        ("deps", ["a", "a"]),
        ("source", {"file": "x", "line": 0}),
    ],
)
def test_schema_reports_path(field, value):
    data = capture()
    data["nodes"][1][field] = value
    with pytest.raises(ValueError) as error:
        analyze(data)
    assert str(error.value).startswith(f"$.nodes[1].{field}")
