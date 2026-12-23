"""Command line interface and reviewed exceptions."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


from .audit import analyze, reduce_capture
from . import policy, report


def _read(path):
    if path.is_dir():
        path = path / "graph.json"
    data = json.loads(path.read_text(encoding="utf8"))
    return data, analyze(data, progress=sys.stderr.isatty())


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
    reduce = sub.add_parser("reduce")
    reduce.add_argument("run", type=Path)
    for action in ("check", "advise", "diff"):
        cmd = sub.add_parser(action)
        formats = ["text", "json"]
        if action == "diff":
            cmd.add_argument("base", type=Path)
        else:
            formats.extend(["sarif", "html"])
            cmd.add_argument("--baseline", type=Path)
        if action == "check":
            cmd.add_argument("--policy", type=Path)
        cmd.add_argument("run", type=Path)
        cmd.add_argument("--format", choices=formats, default="text")
    return parser


def _print(data, result, fmt, baseline):
    if fmt == "html":
        print(report.html(data, result, baseline))
    elif fmt == "sarif":
        print(json.dumps(report.sarif(result)))
    elif fmt == "json":
        print(json.dumps(result, sort_keys=True))
    else:
        for name, value in result.items():
            if name in ("violations", "advice"):
                for item in value:
                    print(name, report.describe(item, result["sources"]))
            elif name not in ("required_edges", "sources"):
                print(name, value)


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        if args.action == "collect":
            _collect(args)
            return 0
        data, result = _read(args.run)
        if args.action == "reduce":
            print(json.dumps(reduce_capture(data, result)))
            return 0
        if args.action == "diff":
            _print(data, policy.diff(_read(args.base)[1], result), args.format, None)
            return 0
        baseline = _read(args.baseline) if args.baseline else None
        base = baseline[1] if baseline else None
        code = 0
        if args.action == "check":
            code = policy.check(result, args.policy, base)
        elif base:
            result["comparison"] = policy.diff(base, result)
        _print(data, result, args.format, baseline)
        return code
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"audit failed: {exc}", file=sys.stderr)
        return 2
