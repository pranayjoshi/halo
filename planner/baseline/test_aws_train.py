"""Tests of baseline/aws_train.py that need no AWS and no GPU: the data variants, the job script, the instance script, a job run with a fake `halo`."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import stat
import subprocess
import sys

os.environ["HALO_AWS_BUCKET"] = "example-bucket"  # no AWS call in these tests
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import aws_judged as A  # noqa: E402
import aws_train as T  # noqa: E402

PREFIXES = ["a", "af", "g", "ga"]


def _row(chosen_call: bool, rejected_call: bool, i: int) -> dict:
    def reply(call: bool) -> list[dict]:
        return [{"role": "assistant", "content": "" if call else f"words {i}", "tool_calls": [{"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}}] if call else []}]

    return {"prompt": [{"role": "user", "content": f"q{i}"}], "chosen": reply(chosen_call), "rejected": reply(rejected_call), "tools": "[]"}


def _published(tmp: pathlib.Path, monkeypatch, n: int = 64) -> pathlib.Path:
    """Small stand-in for the published files: the four kinds and the four id prefixes cycle at different rates, so every source has both kinds."""
    kinds = [(True, True), (True, False), (False, True), (False, False)]
    train = [_row(*kinds[(i // 2) % 4], i) for i in range(n)]
    dev = [_row(*kinds[i % 4], 1000 + i) for i in range(4)]
    (tmp / "dpo_train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in train))
    (tmp / "dpo_dev.jsonl").write_text("".join(json.dumps(r) + "\n" for r in dev))
    (tmp / "dpo_train.meta.jsonl").write_text("".join(json.dumps({"pair": f"{PREFIXES[i % 4]}:x:{i}", "kinds": T.row_kind(r)}) + "\n" for i, r in enumerate(train)))
    spec = json.loads(json.dumps(T.P.TRACKS["qwen"]))
    spec["rows"] = {"dpo_train.jsonl": n, "dpo_dev.jsonl": 4}
    spec["sha256"] = {k: hashlib.sha256((tmp / k).read_bytes()).hexdigest() for k in spec["rows"]}
    monkeypatch.setitem(T.P.TRACKS, "qwen", spec)
    return tmp


def test_variants_partition_the_published_rows(tmp_path, monkeypatch):
    (tmp_path / "src").mkdir()
    src = _published(tmp_path / "src", monkeypatch)
    info = T.build_variants(src, tmp_path / "out")
    v = info["variants"]
    assert (v["full"]["rows"], v["agentic"]["rows"], v["generic"]["rows"]) == (64, 32, 32)
    assert (tmp_path / "out" / "full" / "dpo_train.jsonl").read_bytes() == (src / "dpo_train.jsonl").read_bytes()  # full is the published file
    assert (tmp_path / "out" / "dpo_dev.jsonl").read_bytes() == (src / "dpo_dev.jsonl").read_bytes()  # dev is never cut
    rows = lambda name: set((tmp_path / "out" / name / "dpo_train.jsonl").read_text().splitlines())  # noqa: E731
    assert rows("agentic") | rows("generic") == rows("full") and not rows("agentic") & rows("generic")
    pairs = [json.loads(ln)["pair"] for ln in (src / "dpo_train.meta.jsonl").read_text().splitlines()]
    assert {p.split(":")[0] for p, ln in zip(pairs, (src / "dpo_train.jsonl").read_text().splitlines()) if ln in rows("agentic")} == {"a", "af"}
    assert v["agentic"]["epochs_for_100_updates"] == round(100 * 16 / 32, 2)


def test_balance_guard_stops_small_or_one_sided_variants():
    ok = {"variants": {"agentic": {"rows": 698, "kinds": {}, "chosen_call_share": 0.72}}}
    T.check_variant_balance(ok, {"agentic", "full"})
    for rows, share in ((399, 0.5), (800, 0.19), (800, 0.81)):
        bad = {"variants": {"generic": {"rows": rows, "kinds": {"call>call": 1}, "chosen_call_share": share}}}
        try:
            T.check_variant_balance(bad, {"generic"})
        except SystemExit as e:
            assert "stopping" in str(e)
        else:
            raise AssertionError((rows, share))


def test_changed_file_or_sidecar_is_refused(tmp_path, monkeypatch):
    (tmp_path / "src").mkdir()
    src = _published(tmp_path / "src", monkeypatch)
    lines = (src / "dpo_train.meta.jsonl").read_text().splitlines()
    (src / "dpo_train.meta.jsonl").write_text("\n".join([json.dumps({"pair": "a:x:0", "kinds": "text>text"}), *lines[1:]]) + "\n")
    for expect in ("sidecar", "sha256"):
        try:
            T.build_variants(src, tmp_path / "o")
        except SystemExit as e:
            assert expect in str(e) or "differ" in str(e)
        else:
            raise AssertionError("must stop")
        (src / "dpo_dev.jsonl").write_text((src / "dpo_dev.jsonl").read_text() + "\n")  # then an altered file with the same rows


def test_real_published_files_when_present(tmp_path):
    if not (T.DEFAULT_DATA / "dpo_train.meta.jsonl").is_file():
        return
    v = T.build_variants(T.DEFAULT_DATA, tmp_path / "o")["variants"]
    assert (v["full"]["rows"], v["agentic"]["rows"], v["generic"]["rows"]) == (1600, 698, 902)
    assert v["agentic"]["kinds"] == {"call>call": 316, "call>text": 186, "text>call": 147, "text>text": 49}
    assert v["generic"]["kinds"] == {"call>call": 84, "call>text": 214, "text>call": 253, "text>text": 351}
    T.check_variant_balance({"variants": v}, set(T.VARIANTS))


def test_parse_jobs():
    j = T.parse_jobs("A=full,B=agentic,C=generic,A2=full@43")
    assert [(x["name"], x["variant"], x["seed"], x["gpu"]) for x in j] == [("A", "full", None, 0), ("B", "agentic", None, 1), ("C", "generic", None, 2), ("A2", "full", 43, 3)]
    for bad in ("A=nope", "A=full,A=generic", "1=full", "A=full@x", ""):
        try:
            T.parse_jobs(bad)
        except SystemExit:
            continue
        raise AssertionError(bad)


def test_job_script_and_user_data():
    job = T.render_job_sh("t1", "A=full,B=agentic", 4, "abc123")
    assert "--jobs=A=full,B=agentic" in job and "--smoke-steps=4" in job and "/outputs/code/t1/fork.tgz" in job
    ud = A.render_user_data(tag="t1", fork_url="https://x/fork", adapter_url="https://x/inputs", lora="", job_sh=job, instance_type="g6e.12xlarge", max_hours=6,
                            image=T.HALO_IMAGES["hopper"], docker_flags=T.DOCKER_FLAGS)  # fmt: skip
    assert "@@" not in ud and ud.startswith("#!/bin/bash\nshutdown -h +360") and ud.rstrip().endswith("shutdown -h now")
    assert "docker pull public.ecr.aws/whitecircle/halo:hopper-1.3.0" in ud and "--ulimit memlock=-1" in ud and "--gpus all" in ud
    assert len(ud.encode()) < 16000
    assert subprocess.run(["bash", "-n"], input=ud, text=True).returncode == 0


def test_eval_user_data_unchanged_by_the_parameters():
    job = A.render_job_sh("t1", "qwen", "tuned", "adapters/x", "", "abc123", None)
    ud = A.render_user_data(tag="t1", fork_url="https://x/f", adapter_url="https://x/a", lora="adapters/x", job_sh=job, instance_type="g6.xlarge")
    assert "vllm/vllm-openai:v0.34.0" in ud and "docker run --rm --name job --gpus all --ipc=host  -e PYTHONUNBUFFERED=1" in ud


def test_recipe_line_is_the_manifests():
    manifest = T.ROOT / "submission" / "ft-hf" / "submission.yaml"
    if manifest.is_file():
        assert "halo launch dpo planner/train/inject_pairs/repro/qwen_dpo_lora.yaml -n 1 --report_to=none --output_dir=/tmp/halo_planner_dpo_runs/qwen" in manifest.read_text()
    assert T.RECIPE == "planner/train/inject_pairs/repro/qwen_dpo_lora.yaml"
    recipe = T.ROOT / "train" / "inject_pairs" / "repro" / "qwen_dpo_lora.yaml"
    assert recipe.read_text().count("- /tmp/halo_planner_dpo/qwen") == 1  # the one line each job's copy changes


def test_job_with_a_fake_halo(tmp_path, monkeypatch):
    """The whole _job path: smoke, then real, three jobs on three 'GPUs', adapters copied, metas written, a failing smoke stops the run."""
    (tmp_path / "src").mkdir()
    src = _published(tmp_path / "src", monkeypatch)
    inputs = tmp_path / "outputs" / "train_inputs"
    T.build_variants(src, inputs)
    fork = tmp_path / "fork"
    (fork / "planner" / "train" / "inject_pairs" / "repro").mkdir(parents=True)
    (fork / "planner" / "train" / "inject_pairs" / "repro" / "qwen_dpo_lora.yaml").write_text("model: x\ndataset:\n- /tmp/halo_planner_dpo/qwen\nseed: 42\n")
    fake = tmp_path / "halo"
    fake.write_text("""#!/usr/bin/env python3
import os, sys, pathlib
a = sys.argv
out = [x.split("=", 1)[1] for x in a if x.startswith("--output_dir=")][0]
steps = int([x.split("=", 1)[1] for x in a if x.startswith("--max_steps=")][0]) if any(x.startswith("--max_steps=") for x in a) else 100
if os.environ.get("FAKE_FAIL") and "smoke" in out:
    print("torch.OutOfMemoryError: CUDA out of memory"); sys.exit(1)
print("{'loss': '0.5', 'rewards/accuracies': '1.0'}")
print("{'train_runtime': '3.0', 'epoch': '1.0'}")
c = pathlib.Path(out) / f"checkpoint-{steps}"; c.mkdir(parents=True)
(c / "adapter_model.safetensors").write_bytes(b"x"); (c / "adapter_config.json").write_text("{}"); (c / "optimizer.pt").write_bytes(b"x")
print("GPU", os.environ["CUDA_VISIBLE_DEVICES"], "args", " ".join(a[4:]))
""")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(T, "OUTPUTS", tmp_path / "outputs")
    monkeypatch.setattr(T, "WORK", tmp_path / "work")
    monkeypatch.setattr(T, "TMP", tmp_path / "tmp")
    monkeypatch.setattr(T, "HALO_CWD", str(tmp_path))
    monkeypatch.setenv("TRAIN_HALO_BIN", str(fake))
    monkeypatch.chdir(fork)
    monkeypatch.setattr(T, "prepare_data", lambda job, inputs, data, env: data.mkdir(parents=True, exist_ok=True))  # the datasets library is not needed here
    monkeypatch.setattr(T.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout="/x/snapshots/rev1\n", stderr=""))
    ns = lambda smoke: type("N", (), {"tag": "t", "jobs": "A=full,B=agentic,C=generic,A2=full@43", "smoke_steps": smoke, "commit": "c"})()  # noqa: E731
    try:
        T.job_train(ns(4))
    except SystemExit as e:
        assert e.code == 0
    out = tmp_path / "outputs" / "judged" / "t"
    meta = json.loads((out / "job_meta.json").read_text())
    assert set(meta["smoke"]) == set(meta["real"]) == {"A", "B", "C", "A2"} and all(m["returncode"] == 0 for m in meta["real"].values())
    assert (out / "A" / "adapter" / "adapter_model.safetensors").exists() and not (out / "A" / "adapter" / "optimizer.pt").exists()
    log = (out / "B" / "train.log").read_text()
    assert "--max_steps=100" in log and "GPU 1" in log
    assert "--seed=43" in (out / "A2" / "train.log").read_text() and "--max_steps" not in (out / "A" / "train.log").read_text()
    assert "--per_device_train_batch_size=1 --gradient_accumulation_steps=16" in log
    assert (tmp_path / "work" / "recipes" / "B.yaml").read_text().count("halo_planner_dpo_B/qwen") == 1
    # a smoke that fails stops before the real runs
    monkeypatch.setenv("FAKE_FAIL", "1")
    import shutil

    shutil.rmtree(tmp_path / "tmp", ignore_errors=True)
    shutil.rmtree(out)
    try:
        T.job_train(ns(4))
    except SystemExit as e:
        assert e.code == 1
    meta = json.loads((out / "job_meta.json").read_text())
    assert "real" not in meta and meta["smoke"]["A"]["oom"] is True and not (out / "A").exists()


def test_peaks_by_gpu(tmp_path):
    f = tmp_path / "s.csv"
    f.write_text("timestamp, index, memory.used [MiB], utilization.gpu [%]\n2026/12/07 01:00:00.1, 0, 100 MiB, 5 %\n2026/12/07 01:00:02.1, 0, 300 MiB, 5 %\n2026/12/07 01:00:02.1, 1, 200 MiB, 5 %\n")
    assert T.peaks_by_gpu(f) == {0: 300, 1: 200}


def test_lora_local_flag_exists():
    p = subprocess.run([sys.executable, str(pathlib.Path(A.__file__)), "run", "--help"], capture_output=True, text=True, env={**os.environ, "HALO_AWS_PROFILE": "x"})
    assert "--lora-local" in p.stdout
