"""Exercise collection, policy and comparison from the CLI."""

import json
import sys

from cudagraph_audit.cli import main


def test_commands(tmp_path, capsys):
    data = {
        "schema": 1,
        "variant": "example",
        "buffers": {"a": 8},
        "outputs": [],
        "nodes": [
            {
                "id": "a",
                "deps": [],
                "op": "fill",
                "pure": True,
                "params": 0,
                "reads": [],
                "writes": [["a", 0, 8]],
            }
        ],
    }
    command = [
        "collect",
        "--out",
        str(tmp_path),
        "--",
        sys.executable,
        "-c",
        f"import os;open(os.environ['CUDAGRAPH_AUDIT_OUT'],'w').write({json.dumps(data)!r})",
    ]
    assert main(command) == 0
    assert main(command) == 2
    capsys.readouterr()
    check = ["check", str(tmp_path), "--format", "json"]
    assert main(check) == 1
    key = json.loads(capsys.readouterr().out)["violations"][0]["key"]
    policy = tmp_path / "policy.toml"
    policy.write_text(f"[allow]\n'{key}'='scratch for diagnostics'", encoding="utf8")
    assert main(check + ["--policy", str(policy)]) == 0
    updated = tmp_path / "new.json"
    data["outputs"] = [["a", 0, 8]]
    updated.write_text(json.dumps(data), encoding="utf8")
    assert main(["advise", str(tmp_path)]) == 0
    capsys.readouterr()
    assert main(["diff", str(tmp_path), str(updated), "--format", "json"]) == 0
    assert json.loads(capsys.readouterr().out)["removed"] == [key]
    data["nodes"][0]["pure"] = False
    updated.write_text(json.dumps(data), encoding="utf8")
    assert main(["check", str(updated)]) == 2
    policy.write_text("[allow]\nbad=''", encoding="utf8")
    assert main(check + ["--policy", str(policy)]) == 2
    assert main(["collect", "--out", str(tmp_path)]) == 2
