"""用合成输入核对低秩增量的初值、梯度和重载，隔离 GPU 与剧本依赖。"""

import pytest

torch = pytest.importorskip("torch", minversion="2.6")

from vivy_neural.modules.leiyu_lora import LowRankProjection  # noqa: E402


def test_low_rank_projection_freezes_base_and_roundtrips():
    torch.manual_seed(23)
    projection = torch.nn.Linear(4, 8)
    features = torch.randn(7, 4)
    before = projection(features).detach()
    layer = LowRankProjection(projection, rank=2)
    assert torch.equal(layer(features), before)
    optimizer = torch.optim.SGD([p for p in layer.parameters() if p.requires_grad], lr=0.1)
    for _ in range(2):
        optimizer.zero_grad()
        layer(features).square().mean().backward()
        optimizer.step()
    assert layer.original.weight.grad is None
    assert torch.equal(layer.original(features), before)
    assert not torch.allclose(layer(features), before)
    replica = LowRankProjection(torch.nn.Linear(4, 8), rank=2)
    replica.load_state_dict(layer.state_dict())
    torch.testing.assert_close(layer(features), replica(features))


def test_missing_or_corrupt_snapshot_is_rejected(tmp_path, monkeypatch):
    """用本地空目录和损坏的文件验证在加载前停止。"""
    from vivy_neural.modules import leiyu_pretrained as pretrained

    monkeypatch.setattr(pretrained, "PRETRAINED_MODELS_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        pretrained._verified_snapshot()
    directory = tmp_path / pretrained.BACKBONE_DIR_NAME
    directory.mkdir()
    (directory / "model.safetensors").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="校验失败"):
        pretrained._verified_snapshot()
