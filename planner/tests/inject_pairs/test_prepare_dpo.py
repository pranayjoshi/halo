"""prepare_dpo.py and the retrain recipes: same rows and schema as the launchers, recipes unchanged but for the dataset line."""

import hashlib
import json
import pathlib
import re
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "train" / "glimmer"))
sys.path.insert(0, str(ROOT / "train" / "inject_pairs"))

import hf_train_glimmer as g  # noqa: E402
import prepare_dpo as p  # noqa: E402

ROWS = [
    {"prompt": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c0", "function": {"name": "f", "arguments": {"a": 1}}}]},
                {"role": "tool", "tool_call_id": "c0", "name": "f", "content": "result"}],
     "chosen": [{"role": "assistant", "content": "ok", "reasoning_content": "think"}],
     "rejected": [{"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function",
                                                                          "function": {"name": "g", "arguments": "{}"}}]}],
     "tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}], "reasoning_effort": "low"},
    {"prompt": [{"role": "user", "content": "u2"}], "chosen": [{"role": "assistant", "content": "a"}],
     "rejected": [{"role": "assistant", "content": "b"}], "tools": "[]", "reasoning_effort": "high"},
]


def write(d: pathlib.Path) -> None:
    for name in ("dpo_train.jsonl", "dpo_dev.jsonl"):
        (d / name).write_text("".join(json.dumps(r) + "\n" for r in ROWS))


def test_rows_match_the_glimmer_launcher():
    for r in ROWS:
        assert p.normalize_row(r, True) == g.normalize_pair(r)


def test_qwen_rows_have_no_reasoning_effort_and_the_same_messages():
    for r in ROWS:
        q = p.normalize_row(r, False)
        assert set(q) == {"prompt", "chosen", "rejected", "tools"}
        assert q == {k: v for k, v in g.normalize_pair(r).items() if k != "reasoning_effort"}


def test_every_message_has_the_same_keys():
    row = p.normalize_row(ROWS[0], True)
    for key in ("prompt", "chosen", "rejected"):
        assert all(list(m) == list(p.MSG_KEYS) for m in row[key])


def test_features_and_dataset_match_the_launchers(tmp_path):
    pytest.importorskip("datasets")
    import hf_train_pairs as q  # noqa: PLC0415

    write(tmp_path)
    files = {n: tmp_path / n for n in ("dpo_train.jsonl", "dpo_dev.jsonl")}
    mine = p.build(files, True)
    theirs = g.build_pair_datasets(tmp_path, "dpo_train.jsonl", "dpo_dev.jsonl")
    assert all(mine[s].features == theirs[s].features and mine[s].to_list() == theirs[s].to_list() for s in ("train", "test"))
    mine = p.build(files, False)
    theirs = q.build_datasets(tmp_path)
    assert all(mine[s].features == theirs[s].features and mine[s].to_list() == theirs[s].to_list() for s in ("train", "test"))


def test_check_file_stops_on_a_changed_file(tmp_path):
    f = tmp_path / "dpo_dev.jsonl"
    f.write_text('{"a": 1}\n')
    spec = {"rows": {"dpo_dev.jsonl": 1}, "sha256": {"dpo_dev.jsonl": hashlib.sha256(f.read_bytes()).hexdigest()}}
    p.check_file("dpo_dev.jsonl", f, spec)
    f.write_text('{"a": 2}\n')
    with pytest.raises(SystemExit):
        p.check_file("dpo_dev.jsonl", f, spec)


@pytest.mark.parametrize("track,src", [("glimmer", "glimmer_dpo_lora.yaml"), ("qwen", "qwen_dpo_lora.yaml")])
def test_retrain_recipe_differs_from_the_trained_one_only_in_header_dataset_and_template_lines(track, src):
    base = (ROOT / "train" / "inject_pairs" / src).read_text().splitlines()
    repro = (ROOT / "train" / "inject_pairs" / "repro" / src).read_text().splitlines()
    # the repro file is the original with a comment header put in front
    assert len(repro) > len(base)
    diff = [(a, b) for a, b in zip(base, repro[-len(base):]) if a != b]
    expected = [("- PLACEHOLDER/path/to/dataset_dir", f"- {p.OUT_ROOT}/{track}")]
    if track == "glimmer":  # the template is staged next to the dataset: same file, absolute path
        expected.append(("chat_template: jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja",
                         f"chat_template: {p.OUT_ROOT}/muse-glimmer-reasoning-effort.jinja"))  # fmt: skip
    assert diff == expected


@pytest.mark.parametrize("track", ["glimmer", "qwen"])
def test_the_command_in_the_recipe_header_names_files_that_exist(track):
    text = (ROOT / "train" / "inject_pairs" / "repro" / f"{track}_dpo_lora.yaml").read_text()
    line = next(x for x in text.splitlines() if x.startswith("#   python3 planner/"))
    assert f"prepare_dpo.py {track} &&" in line and "--report_to=none" in line and "-n 1" in line
    for rel in re.findall(r"planner/(\S+\.(?:py|yaml))", line):
        assert (ROOT / rel).exists(), rel
    assert f"{p.OUT_ROOT}/{track}" in text


@pytest.mark.skipif(not (ROOT / "data" / "inject_pairs" / "g2" / "dpo_train.jsonl").exists(), reason="local data not present")
@pytest.mark.parametrize("track,folder", [("glimmer", "g2"), ("qwen", "q12b")])
def test_pinned_counts_and_hashes_match_the_local_files(track, folder):
    spec = p.TRACKS[track]
    for name in spec["rows"]:
        p.check_file(name, ROOT / "data" / "inject_pairs" / folder / name, spec)


def test_template_is_staged_when_it_matches_and_refused_when_it_does_not(tmp_path, monkeypatch):
    spec = {"template": {"source": "jinja-templates/x/t.jinja", "sha256": hashlib.sha256(b"template").hexdigest()}}
    src = tmp_path / "cwd" / "jinja-templates" / "x"
    src.mkdir(parents=True)
    (src / "t.jinja").write_bytes(b"template")
    monkeypatch.chdir(tmp_path / "cwd")
    out = p.stage_template(spec, tmp_path / "out")
    assert out == tmp_path / "out" / "t.jinja" and out.read_bytes() == b"template"
    (src / "t.jinja").write_bytes(b"changed")
    with pytest.raises(SystemExit):
        p.stage_template(spec, tmp_path / "out2")


@pytest.mark.skipif(not (ROOT / "third_party" / "halo").exists(), reason="Halo clone not present")
def test_the_pinned_template_hash_is_halos_file():
    spec = p.TRACKS["glimmer"]["template"]
    data = (ROOT / "third_party" / "halo" / spec["source"]).read_bytes()
    assert hashlib.sha256(data).hexdigest() == spec["sha256"]
