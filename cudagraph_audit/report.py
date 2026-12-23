"""Standalone graph reports and SARIF 2.1.0 diagnostics."""

from html import escape
import json
from pathlib import Path
from hashlib import sha256
from urllib.parse import quote
import networkx as nx
from .policy import key

_ACTIONS = {
    "timing-overlap": "CUPTI intervals overlap a dependency. Gap analysis is unavailable.",
    "dead-operation": "Verify escaping outputs before removing this operation.",
    "unread-write": "Check whether the indicated byte ranges can be skipped.",
    "repeat": "Reuse the earlier result only if available and its lifetime permits.",
    "fusion": "Review synchronization, launch geometry and occupancy before fusion.",
    "serialization": "Retain the preserve edges when testing removal of this dependency.",
    "transitive-edge": "The alternate path preserves ordering.",
    "redundant-wait": "Check external observers before removing this wait individually.",
    "activity-gap": "Inspect a GPU timeline to determine the cause.",
}


def describe(item, sources):
    sites = []
    for site in item["sites"]:
        src = sources.get(site)
        sites.append(f"{site} ({src['file']}:{src['line']})" if src else site)
    evidence = {k: v for k, v in item.items() if k not in ("sites", "rule")}
    return f"{item['rule']}  {' → '.join(sites)}  {json.dumps(evidence)}  {_ACTIONS[item['rule']]}"


def _diagnostic(result, item, level):
    identity = key(result["variant"], item)
    locations = []
    for site in item["sites"]:
        if src := result["sources"].get(site):
            locations.append(
                {
                    "physicalLocation": {
                        "artifactLocation": {"uri": quote(src["file"])},
                        "region": {"startLine": src["line"]},
                    }
                }
            )
    entry = {
        "ruleId": item["rule"],
        "level": level,
        "message": {"text": describe(item, result["sources"])},
        "partialFingerprints": {"audit/v1": sha256(identity.encode()).hexdigest()},
    }
    if locations:
        entry["locations"] = locations[:1]
    if "reason" in item:
        entry["suppressions"] = [{"kind": "external", "justification": item["reason"]}]
    return entry


def sarif(result):
    diagnostics = [
        _diagnostic(result, i, level)
        for group, level in (("violations", "error"), ("advice", "note"))
        for i in result[group]
    ]
    for reason in result.get("regressions", []):
        diagnostics.append(
            {"ruleId": "regression", "level": "error", "message": {"text": reason}}
        )
    return {
        "version": "2.1.0",
        "runs": [
            {"tool": {"driver": {"name": "cudagraph-audit"}}, "results": diagnostics}
        ],
    }


def _layout(nodes):
    graph = nx.DiGraph()
    for n in nodes:
        graph.add_node(n["id"])
        graph.add_edges_from((p, n["id"]) for p in n["deps"])
    return {
        site: (20 + 220 * x, 20 + 70 * y)
        for y, row in enumerate(nx.topological_generations(graph))
        for x, site in enumerate(sorted(row))
    }


def _diagram(data, result):
    coords = _layout(data["nodes"])
    width = max(x for x, _ in coords.values()) + 210
    height = max(y for _, y in coords.values()) + 70

    dead = {
        i["sites"][0] for i in result["violations"] if i["rule"] == "dead-operation"
    }
    removable = {
        tuple(i["sites"])
        for i in result["advice"]
        if i["rule"] in ("serialization", "transitive-edge")
    }
    yield f'<div class="canvas"><svg width="{width}" height="{height}">'
    for node in data["nodes"]:
        site = node["id"]
        x, y = coords[site]
        for p in node["deps"]:
            a, b = coords[p]
            style = "candidate" if (p, site) in removable else ""
            yield f'<path class="{style}" d="M{a+90} {b+34} L{x+90} {y}"/>'
    yield from _vertices(coords, dead, set(result.get("critical_path", [])))
    yield "</svg></div>"


def _vertices(coords, dead, critical):
    for site, (x, y) in coords.items():
        style = ("dead " if site in dead else "") + (
            "critical" if site in critical else ""
        )
        yield (
            f'<g data-site="{escape(site)}" transform="translate({x},{y})">'
            f'<rect class="{style}" width="180" height="34" rx="6"/>'
            f'<text x="9" y="22">{escape(site[:20])}</text>'
            f"<title>{escape(site)}</title></g>"
        )


def html(data, result, baseline=None):
    parts = [Path(__file__).with_name("report.html").read_text(encoding="utf8")]
    for label, (capture, facts) in ([("Baseline", baseline)] if baseline else []) + [
        ("Current", (data, result))
    ]:
        parts.append(f'<section><h2>{label} · {escape(facts["variant"])}</h2>')
        summary = {
            k: facts[k]
            for k in ("mode", "operations", "opaque", "span_ns", "regressions", "stale")
            if k in facts
        }
        parts.append(f"<pre>{escape(json.dumps(summary,indent=2))}</pre>")
        parts.extend(_diagram(capture, facts))
        for item in facts["violations"] + facts["advice"]:
            parts.append(
                f'<p data-sites="{escape(json.dumps(item["sites"]))}">'
                f'{escape(describe(item,facts["sources"]))}</p>'
            )
        for node in capture["nodes"]:
            parts.append(
                f'<details data-sites="{escape(json.dumps([node["id"]]))}">'
                f'<summary>{escape(node["id"])} · {escape(node.get("op",""))}</summary>'
                f"<pre>{escape(json.dumps(node,indent=2))}</pre></details>"
            )
        parts.append("</section>")
    return "".join(parts) + "</main>"
