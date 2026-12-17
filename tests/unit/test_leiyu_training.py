"""用原创合成样例跑通 CPU 训练、重载和跨场次泄漏检查。"""

import json
import runpy

import pytest

torch = pytest.importorskip("torch", minversion="2.6")

from vivy_neural.modules.leiyu_fusion import load_fusion  # noqa: E402
from vivy_neural.modules.leiyu_pretrained import restore_perception  # noqa: E402
from vivy_neural.utils import paths  # noqa: E402

DATA = paths.PROJECT_ROOT / "tests" / "fixtures" / "neural"
TRAINING = runpy.run_path(str(paths.PROJECT_ROOT / "scripts" / "train_leiyu.py"))


@pytest.mark.parametrize("oof_args", [["--oof", str(DATA / "oof.jsonl")], ["--oof-epochs", "1"]])
def test_train_and_reload_fusion(tmp_path, monkeypatch, oof_args):
    monkeypatch.setattr(paths, "OTHER_MODELS_DIR", tmp_path)
    checkpoint = TRAINING["main"](
        [
            "--data",
            str(DATA),
            "--epochs",
            "1",
            *oof_args,
            "--teacher",
            str(DATA / "teacher.jsonl"),
        ]
    )
    assert checkpoint.name == "LeiyuFusion_v1_120.pt"
    model, encode = restore_perception(checkpoint, "cpu")
    output = model(encode([{"utterance": "今天也一起散步吗？"}]))
    assert torch.isfinite(output["appraisal"]).all()
    fusion = load_fusion(checkpoint, "cpu")
    assert sum(param.numel() for param in fusion.parameters()) == 44
    assert fusion.gate_weight.count_nonzero()


def test_scene_oof_restores_input_order_and_ignores_held_labels():
    train, _ = TRAINING["load_scenes"](DATA)
    predict = TRAINING["scene_oof"]
    settings = dict(encoder="mean", device="cpu", epochs=1, batch=2)
    original = predict(train, **settings)
    # 原顺序为 A1、A2、B1。只改 A 场标签，把 B1 移到开头，保留 A1 到 A2 的历史。
    changed = [dict(row, speaker_intent="celebrate", speaker_valence=0.99) for row in train[:2]]
    mixed = predict([train[2], *changed], **settings)
    assert original.shape == (3, 11)
    torch.testing.assert_close(mixed[1:], original[:2])
    assert not torch.allclose(mixed[0], original[2])
    with pytest.raises(ValueError, match="至少需要两个"):
        predict(train[:2], **settings)


def test_train_without_fusion(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "OTHER_MODELS_DIR", tmp_path)
    checkpoint = TRAINING["main"](["--data", str(DATA), "--epochs", "1"])
    assert checkpoint.name == "Leiyu_v1_1.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert saved["config"]["encoder"] == "mean"
    assert "fusion_state" not in saved


@pytest.mark.parametrize("change", [{"split": "test"}, {"turn_id": "02"}, {"scene_id": "C"}])
def test_reject_misaligned_external_readings(tmp_path, change):
    train, _ = TRAINING["load_scenes"](DATA)
    path = tmp_path / "readings.jsonl"
    lines = (DATA / "oof.jsonl").read_text("utf-8").splitlines()
    lines[0] = json.dumps({**json.loads(lines[0]), **change})
    path.write_text("\n".join(lines), encoding="utf-8")
    with pytest.raises(ValueError, match="不匹配"):
        TRAINING["aligned_readings"](path, train)


def test_reject_scene_overlap(tmp_path):
    (tmp_path / "train.jsonl").write_bytes((DATA / "train.jsonl").read_bytes())
    row = json.loads((DATA / "val.jsonl").read_text("utf-8"))
    row["scene_id"] = "A"
    (tmp_path / "val.jsonl").write_text(json.dumps(row), encoding="utf-8")
    with pytest.raises(ValueError, match="场次交叉"):
        TRAINING["load_scenes"](tmp_path)
