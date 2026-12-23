"""Compare evidence independently of finding identity."""

import json
import tomllib


def _canonical(item):
    ranges = []
    writers = []
    for i, (name, start, end) in enumerate(item.get("ranges", ())):
        writer = item["overwritten_by"][i] if "overwritten_by" in item else None
        if (
            ranges
            and ranges[-1][0] == name
            and ranges[-1][2] == start
            and writers[-1] == writer
        ):
            ranges[-1][2] = end
        else:
            ranges.append([name, start, end])
            writers.append(writer)
    evidence = dict(item)
    if "ranges" in item:
        evidence["ranges"] = ranges
    if "overwritten_by" in item:
        evidence["overwritten_by"] = writers
    return evidence


def key(variant, item):
    ranges = []
    for name, start, end in sorted(item.get("ranges", ())):
        if ranges and ranges[-1][0] == name and ranges[-1][2] == start:
            ranges[-1][2] = end
        else:
            ranges.append([name, start, end])
    return json.dumps(
        [variant, item["rule"], *item["sites"], ranges], separators=(",", ":")
    )


def _index(result):
    return {
        key(result["variant"], item): _canonical(item)
        for item in result["violations"] + result["advice"]
    }


def _compatible(base, current):
    if base["variant"] != current["variant"] or base["mode"] != current["mode"]:
        raise ValueError("incompatible variants or capture modes")


def diff(base, current):
    _compatible(base, current)
    old, new = _index(base), _index(current)
    metrics = ("operations", "nodes", "span_ns", "required_span_ns")
    return {
        "added": sorted(new.keys() - old.keys()),
        "removed": sorted(old.keys() - new.keys()),
        "changed": [
            {"key": k, "before": old[k], "after": new[k]}
            for k in sorted(old.keys() & new.keys())
            if old[k] != new[k]
        ],
        "delta": {
            k: current[k] - base[k] for k in metrics if k in base and k in current
        },
        "opaque_before": sorted(base["opaque"]),
        "opaque_after": sorted(current["opaque"]),
        "timed_before": "span_ns" in base,
        "timed_after": "span_ns" in current,
    }


def _policy(path):
    policy = tomllib.loads(path.read_text(encoding="utf8")) if path else {}
    allow = policy.pop("allow", {})
    if not isinstance(allow, dict) or not all(
        isinstance(v, str) and v.strip() for v in allow.values()
    ):
        raise ValueError("each exception needs a reason")
    flags = {"require_complete", "fail_stale", "fail_coverage_loss", "fail_reuse_loss"}
    limits = {"max_gap_growth_ns", "max_span_growth_ns"}
    for k, v in policy.items():
        if k in flags and isinstance(v, bool):
            continue
        if k in limits and isinstance(v, int) and not isinstance(v, bool) and v >= 0:
            continue
        raise ValueError(f"invalid policy setting {k}")
    return policy, allow


def _regressions(base, current, policy):
    _compatible(base, current)
    if policy.get("fail_coverage_loss") and set(current["opaque"]) - set(
        base["opaque"]
    ):
        yield "coverage-loss"
    if "max_span_growth_ns" in policy:
        if "span_ns" not in base or "span_ns" not in current:
            raise ValueError("span comparison requires durations")
        if current["span_ns"] - base["span_ns"] > policy["max_span_growth_ns"]:
            yield "span-growth"
    if "max_gap_growth_ns" in policy and not (
        base["gaps_available"] and current["gaps_available"]
    ):
        raise ValueError("gap comparison requires consistent timestamps")
    if "max_gap_growth_ns" in policy:
        gaps = {
            tuple(i["sites"]): i["gap_ns"]
            for i in base["advice"]
            if i["rule"] == "activity-gap"
        }
        for item in current["advice"]:
            if (
                item["rule"] == "activity-gap"
                and item["gap_ns"] - gaps.get(tuple(item["sites"]), 0)
                > policy["max_gap_growth_ns"]
            ):
                yield key(current["variant"], item)
    if policy.get("fail_reuse_loss"):
        reusable = {i["sites"][-1] for i in base["advice"] if i.get("available")}
        for item in current["advice"]:
            if (
                item["rule"] == "repeat"
                and not item["available"]
                and item["sites"][-1] in reusable
            ):
                yield key(current["variant"], item)


def check(result, path, base):
    policy, allow = _policy(path)
    if not base and policy.keys() - {"require_complete", "fail_stale"}:
        raise ValueError("regression policies require --baseline")
    result["regressions"] = list(_regressions(base, result, policy)) if base else []
    existing = {key(base["variant"], i) for i in base["violations"]} if base else set()
    seen = set()
    for item in result["violations"]:
        identity = key(result["variant"], item)
        item["key"] = identity
        item.pop("reason", None)
        if identity in allow:
            item["reason"] = allow[identity]
        elif identity in existing:
            item["reason"] = "present in baseline"
        seen.add(identity)
    result["stale"] = sorted(set(allow) - seen)
    if result["opaque"] and (
        policy.get("require_complete") or len(result["opaque"]) == result["operations"]
    ):
        return 2
    return int(
        bool(
            seen - set(allow) - existing
            or result["regressions"]
            or (policy.get("fail_stale") and result["stale"])
        )
    )
