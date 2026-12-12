"""The joined adapter equals the sum of the two adapters' deltas (train/wc_grpo/hf_train_wc.py: join_adapters)."""

import importlib.util
import json
import pathlib

import pytest

torch = pytest.importorskip("torch")
st = pytest.importorskip("safetensors.torch")

HERE = pathlib.Path(__file__).resolve()
spec = importlib.util.spec_from_file_location("hf_train_wc", HERE.parents[2] / "train" / "wc_grpo" / "hf_train_wc.py")
wc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wc)


def _adapter(d: pathlib.Path, r: int, alpha: float, seed: int) -> dict:
    g = torch.Generator().manual_seed(seed)
    w = {}
    for m in ("q_proj", "down_proj"):
        w[f"base_model.model.layers.0.{m}.lora_A.weight"] = torch.randn(r, 16, generator=g)
        w[f"base_model.model.layers.0.{m}.lora_B.weight"] = torch.randn(12, r, generator=g)
    d.mkdir(parents=True)
    st.save_file(w, str(d / "adapter_model.safetensors"))
    (d / "adapter_config.json").write_text(json.dumps({"r": r, "lora_alpha": alpha, "peft_type": "LORA"}))
    return w


@pytest.mark.parametrize(("r2", "alpha2"), [(4, 8), (8, 8)])
def test_join_is_exact(tmp_path, r2, alpha2):
    w1 = _adapter(tmp_path / "a", 4, 8, 0)
    w2 = _adapter(tmp_path / "b", r2, alpha2, 1)
    wc.join_adapters(tmp_path / "a", tmp_path / "b", tmp_path / "j")
    cfg = json.loads((tmp_path / "j" / "adapter_config.json").read_text())
    wj = st.load_file(str(tmp_path / "j" / "adapter_model.safetensors"))
    s1, s2, sj = 8 / 4, alpha2 / r2, cfg["lora_alpha"] / cfg["r"]
    assert cfg["r"] == 4 + r2
    for m in ("q_proj", "down_proj"):
        a, b = f"base_model.model.layers.0.{m}.lora_A.weight", f"base_model.model.layers.0.{m}.lora_B.weight"
        want = s1 * w1[b] @ w1[a] + s2 * w2[b] @ w2[a]
        got = sj * wj[b] @ wj[a]
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
