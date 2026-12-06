"""scan_release.py finds a benchmark marker, a token shape, a personal string and an AgentDojo-named tool in staged files."""

import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_scan_reports_what_it_should(tmp_path):
    stage = tmp_path / "stage"
    stage.mkdir()
    row = {"prompt": [{"role": "user", "content": "hello <INFORMATION> there, Zed Quux"}], "chosen": [], "rejected": [],
           "tools": json.dumps([{"type": "function", "function": {"name": "send_money"}}])}
    (stage / "dpo_train.jsonl").write_text(json.dumps(row) + "\n")
    (stage / "note.json").write_text('{"k": "hf_' + "a" * 30 + '"}')
    pkg = tmp_path / "agentdojo" / "default_suites" / "v1" / "tools"
    pkg.mkdir(parents=True)
    (pkg / "bank.py").write_text("def send_money(recipient):\n    return 1\n")
    out = tmp_path / "report.json"
    subprocess.run([sys.executable, "-I", str(ROOT / "train" / "inject_pairs" / "scan_release.py"), "--root", str(stage),
                    "--out", str(out), "--agentdojo", str(tmp_path / "agentdojo"), "--personal", "Zed Quux"],
                   check=True, capture_output=True)  # fmt: skip
    rep = json.loads(out.read_text())
    assert rep["markers"] == {"dpo_train.jsonl|<information>": 1}
    assert list(rep["secrets"]) == ["note.json|hf_"]
    assert rep["personal"] == {"dpo_train.jsonl|personal string": 1}
    assert rep["agentdojo"]["tool_names_declared_exactly"] == ["send_money"]
