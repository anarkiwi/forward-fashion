"""Command line interface and reviewed exceptions."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib

from .analysis import analyze


def _read(path):
    if path.is_dir():
        path = path / "graph.json"
    return analyze(
        json.loads(path.read_text(encoding="utf8")), progress=sys.stderr.isatty()
    )


def _key(variant, item):
    return json.dumps(
        [variant, item["rule"], *item["sites"], item.get("ranges", [])],
        separators=(",", ":"),
    )


def _check(result, path):
    policy = tomllib.loads(path.read_text(encoding="utf8")) if path else {}
    if set(policy) - {"allow", "require_complete"} or not isinstance(
        policy.get("require_complete", False), bool
    ):
        raise ValueError("invalid policy")
    allow = policy.get("allow", {})
    if not isinstance(allow, dict) or not all(
        isinstance(v, str) and v.strip() for v in allow.values()
    ):
        raise ValueError("each exception needs a reason")
    seen = set()
    for item in result["violations"]:
        key = _key(result["variant"], item)
        item["key"] = key
        if key in allow:
            item["reason"] = allow[key]
        seen.add(key)
    result["stale"] = sorted(set(allow) - seen)
    if result["opaque"] and (
        policy.get("require_complete") or len(result["opaque"]) == result["operations"]
    ):
        return 2
    return int(bool(seen - set(allow)))


def _diff(base, current):
    if base["variant"] != current["variant"]:
        raise ValueError("incompatible variants")

    def findings(result):
        return {
            _key(result["variant"], item)
            for item in result["violations"] + result["advice"]
        }

    old, new = findings(base), findings(current)
    return {
        "added": sorted(new - old),
        "removed": sorted(old - new),
        "delta": {
            k: current[k] - base[k]
            for k in ("operations", "nodes", "span_ns", "required_span_ns")
            if k in base and k in current
        },
        "opaque_before": base["opaque"],
        "opaque_after": current["opaque"],
    }


def _collect(args):
    command = args.command
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        raise ValueError("missing benchmark command")
    args.out.mkdir(exist_ok=True, parents=True)
    target = args.out.resolve() / "graph.json"
    if target.exists():
        raise ValueError(f"already exists: {target}")
    subprocess.run(
        command, check=True, env={**os.environ, "CUDAGRAPH_AUDIT_OUT": str(target)}
    )
    _read(target)
    print(target)


def _parser():
    parser = argparse.ArgumentParser(prog="forward-fashion")
    sub = parser.add_subparsers(dest="action", required=True)
    collect = sub.add_parser("collect")
    collect.add_argument("--out", type=Path, required=True)
    collect.add_argument("command", nargs=argparse.REMAINDER)
    for action in ("check", "advise", "diff"):
        cmd = sub.add_parser(action)
        if action == "diff":
            cmd.add_argument("base", type=Path)
        if action == "check":
            cmd.add_argument("--policy", type=Path)
        cmd.add_argument("run", type=Path)
        cmd.add_argument("--format", choices=["text", "json"], default="text")
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        if args.action == "collect":
            _collect(args)
            return 0
        result = _read(args.run)
        code = 0
        if args.action == "check":
            code = _check(result, args.policy)
        if args.action == "diff":
            result = _diff(_read(args.base), result)
        if args.format == "json":
            print(json.dumps(result, sort_keys=True))
        else:
            for key, value in result.items():
                if key in ("violations", "advice"):
                    for item in value:
                        print(
                            key,
                            item["rule"],
                            " -> ".join(item["sites"]),
                            {
                                k: v
                                for k, v in item.items()
                                if k not in ("rule", "sites")
                            },
                        )
                elif key != "required_edges":
                    print(key, value)
        return code
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"audit failed: {exc}", file=sys.stderr)
        return 2
