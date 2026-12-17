"""从固定离线快照提取冻结中文语义特征，训练与部署共享同一分词、池化和空路规则。"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path

import torch
from torch import Tensor

from vivy_neural.modules.leiyu_neural import LeiyuNetwork, NeuralConfig, encode_inputs, input_fields
from vivy_neural.utils.paths import PRETRAINED_MODELS_DIR

BACKBONE_REPO = "Johnson8187/Chinese-Emotion-Small"
BACKBONE_REVISION = "a8b83db21e778e99d56058124eaab4ab99efe598"
BACKBONE_DIR_NAME = "Chinese_Emotion_Small_a8b83db2"
SNAPSHOT_SHA256 = {
    "model.safetensors": "d4c069979d00ca87d2420fd3649f30c06824185b86ffc39b0f24bb0db0488fc5",
    "added_tokens.json": "b6615bdf7e898c95436818c6f47ebe5cb73486962c2f9c49ad2890434598f51d",
    "config.json": "6b5291088371af226497f838d3045497782327c7a4b034510cc2ecf254817f3f",
    "special_tokens_map.json": "b70b72bbc44ed96ae896e1b26d2d269d40a58709c9de1428c9bbfa872fe7f7ce",
    "spm.model": "13c8d666d62a7bc4ac8f040aab68e942c861f93303156cc28f5c7e885d86d6e3",
    "tokenizer.json": "b62eef09f53b32da7928f88221ed3fd3c5b1364cee7d0e7ee5ec1bf492b9a63d",
    "tokenizer_config.json": "395eb8aab070d3597fedf180a87fd9476e561c7a1e2609771b867127f0e1d35c",
}


def _verified_snapshot() -> Path:
    """逐项核对本地文件，缺文件或摘要不符即停止。推理不下载权重。"""
    directory = PRETRAINED_MODELS_DIR / BACKBONE_DIR_NAME
    for name, expected in SNAPSHOT_SHA256.items():
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(f"缺少 {path}，请按 docs/神经混合方案.md 准备固定快照")
        with path.open("rb") as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"预训练快照文件校验失败：{name}")
    return directory


def build_input_encoder(
    config: NeuralConfig, device: str, check: Callable[[], None] | None = None
) -> Callable[[list[dict]], Tensor]:
    """准备字符或冻结语义编码器。返回按行对齐的张量，可一次常驻显存用于多轮训练。"""
    if config.encoder != "deberta":
        return lambda rows: encode_inputs(rows, config).to(device)

    from transformers import AutoModel, AutoTokenizer
    from transformers.utils import logging

    logging.disable_progress_bar()
    snapshot = _verified_snapshot()
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False
    )
    backbone = (
        AutoModel.from_pretrained(
            snapshot, local_files_only=True, trust_remote_code=False, use_safetensors=True
        )
        .to(device)
        .requires_grad_(False)
        .eval()
    )
    if backbone.config.hidden_size != 768:
        raise ValueError("预训练快照维度与多任务读出不匹配")

    @torch.no_grad()
    def encode(rows: list[dict]) -> Tensor:
        fields = list(input_fields(rows, config))
        # 上一轮台词常在当前分片重复出现，角色组合也有大量重复。各字段独立编码所以可复用。
        texts = list(dict.fromkeys(text for group in fields for text in group if text))
        bank = torch.zeros(len(texts) + 1, 768, device=device)
        indices = {text: i for i, text in enumerate(texts, 1)}
        for offset in range(0, len(texts), 32):
            if check is not None and offset % 256 == 0:
                check()
            selected = texts[offset : offset + 32]
            tokens = tokenizer(
                selected,
                padding=True,
                truncation=True,
                max_length=config.max_tokens,
                return_tensors="pt",
            ).to(device)
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=torch.device(device).type == "cuda"
            ):
                hidden = backbone(**tokens).last_hidden_state.float()
            mask = tokens["attention_mask"].unsqueeze(-1)
            pooled = (hidden[:, 0] + (hidden * mask).sum(1) / mask.sum(1)) / 2
            bank[offset + 1 : offset + 1 + len(selected)] = pooled
        lookup = torch.tensor(
            [[indices.get(text, 0) for text in group] for group in fields],
            dtype=torch.long,
            device=device,
        ).reshape(len(rows), 4)
        return bank[lookup]

    # 供封版清单记录真正使用的分词器和基础权重文件。
    encode.snapshot_directory = snapshot
    return encode


def restore_perception(checkpoint: Path, device: str, check: Callable[[], None] | None = None):
    """让重放、延迟评测与人格候选从相同权重恢复编码器、读出和输入变换。"""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = NeuralConfig(**saved["config"])
    if config.encoder == "lora":
        from vivy_neural.modules.leiyu_lora import AdaptedEncoder

        model = AdaptedEncoder(config)
        model.load_adapter(saved["state_dict"])
        encode = model.encode
    else:
        model = LeiyuNetwork(config)
        model.load_state_dict(saved["state_dict"])
        encode = build_input_encoder(config, device, check)
    return model.to(device).eval(), encode
