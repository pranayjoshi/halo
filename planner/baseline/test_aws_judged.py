"""Tests of baseline/aws_judged.py that need no AWS: link signing, tag pieces, the instance script."""

from __future__ import annotations

import datetime as dt
import os
import pathlib
import subprocess
import sys
import urllib.parse

os.environ["HALO_AWS_BUCKET"] = "example-bucket"  # no AWS call in these tests
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import aws_judged as A  # noqa: E402

CREDS = {"AccessKeyId": "AKIDEXAMPLE", "SecretAccessKey": "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY", "SessionToken": "tok/en+with=chars" * 60}


def test_presign_shape_and_stability():
    now = dt.datetime(2026, 12, 6, 10, 0, 0, tzinfo=dt.timezone.utc)
    u = A.presign("PUT", "out/t/results.tgz", CREDS, now=now)
    assert u == A.presign("PUT", "out/t/results.tgz", CREDS, now=now)
    assert u != A.presign("GET", "out/t/results.tgz", CREDS, now=now)
    q = urllib.parse.parse_qs(urllib.parse.urlparse(u).query)
    assert q["X-Amz-Date"] == ["20261206T100000Z"] and q["X-Amz-SignedHeaders"] == ["host"] and q["X-Amz-Security-Token"] == [CREDS["SessionToken"]]
    assert urllib.parse.urlparse(u).netloc == f"{A.bucket()}.s3.{A.REGION}.amazonaws.com"
    assert len(q["X-Amz-Signature"][0]) == 64


def test_tag_pieces_roundtrip_and_alphabet():
    u = A.presign("PUT", "out/t/results.tgz", CREDS)
    tags = A.chunk_tags("res", u, 7)
    assert all(len(v) <= A.TAG_VALUE_MAX for _, v in tags)
    assert all(__import__("re").fullmatch(r"[A-Za-z0-9_.:/=+@ -]*", v) for _, v in tags)  # what EC2 allows in a tag value
    d = dict(tags)
    assert A.join_tags("res", d.__getitem__) == u
    d["res1"] = "8." + d["res1"].split(".", 1)[1]  # a piece from another generation
    assert A.join_tags("res", d.__getitem__) is None
    assert len(A.chunk_tags("res", u, 1)) + len(A.chunk_tags("log", u, 1)) + 5 <= 50  # EC2 allows 50 tags


def test_user_data_renders_and_parses():
    job = A.render_job_sh("t1", "qwen", "base,tuned", "adapters/x", "--parts attack,benign --pairs-per-suite 560", "abc123", None)
    assert "'--eval-args=--parts attack,benign --pairs-per-suite 560'" in job and "--runs=base,tuned" in job
    ud = A.render_user_data(tag="t1", fork_url="https://x/fork", adapter_url="https://x/adapter", lora="adapters/x", job_sh=job, instance_type="p5.4xlarge")
    assert "@@" not in ud and ud.startswith("#!/bin/bash\nshutdown -h +480") and ud.rstrip().endswith("shutdown -h now")
    assert "--gpus all --ipc=host" in ud and "-v /data/outputs:/outputs" in ud and "vllm/vllm-openai:v0.34.0" in ud
    assert len(ud.encode()) < 16000
    assert subprocess.run(["bash", "-n"], input=ud, text=True).returncode == 0
    helper = ud.split("<<'PYEOF'\n", 1)[1].split("\nPYEOF", 1)[0]
    compile(helper, "helper.py", "exec")


def test_spend_cap_and_hourly():
    assert 6.88 < A.hourly("p5.4xlarge", 300) < 7.2
    assert A.EXPECTED_HOURS["muse_glimmer"] * A.hourly("p5.4xlarge", 300) < A.SPEND_CAP / 2
