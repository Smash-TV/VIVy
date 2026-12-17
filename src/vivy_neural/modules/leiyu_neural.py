"""《雷雨》神经感知实验。PyTorch 模型从当前可观测文本和上一轮台词预测评价及派生标签。

训练读取入口仅支持训练和验证场次。文本张量化和推理与监督目标独立，
模型没有运行时状态，也不修改人格状态。字符哈希规则固定，无需从全剧拟合词表。
"""

from __future__ import annotations

import json
import unicodedata
import zlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from vivy_neural.core.state import APPRAISAL_RANGES

APPRAISAL_KEYS = tuple(APPRAISAL_RANGES)
INTENTS = ("assist", "celebrate", "clarify", "comfort", "engage_social", "set_boundary")
EMOTIONS = (
    "angry",
    "anxious",
    "calm",
    "excited",
    "happy",
    "neutral",
    "relieved",
    "sad",
    "surprised",
    "tired",
)
REGULATIONS = ("modify_situation", "none", "pause_or_boundary", "reappraise", "redirect_attention")
CLASS_LABELS = {"intent": INTENTS, "emotion": EMOTIONS, "regulation": REGULATIONS}


@dataclass(frozen=True)
class NeuralConfig:
    """用于建模、消融和复现模型输入的全部配置。"""

    buckets: int = 8192
    width: int = 64
    dropout: float = 0.15
    encoder: str = "mean"
    context: bool = True
    cues: bool = True
    max_tokens: int = 96
    rank: int = 8
    adapt_layers: int = 4
    field_dropout: float = 0.0
    history_turns: int = 1
    backbone: str = "mdeberta"

    def __post_init__(self) -> None:
        if self.encoder not in ("mean", "attention", "deberta", "lora"):
            raise ValueError("未知编码器")
        if self.backbone != "mdeberta":
            raise ValueError("未知的中文编码骨干")
        if self.encoder == "lora" and (
            self.max_tokens < 96 or self.rank < 1 or not 1 <= self.adapt_layers <= 12
        ):
            raise ValueError("低秩编码器的秩、层数或最大长度无效")
        if self.width < 1 or self.buckets < 2 or self.max_tokens < 1:
            raise ValueError("无效的特征维度")
        if self.encoder == "attention" and self.width % 4:
            raise ValueError("注意力表示维度必须能被四个头整除")
        if not 0.0 <= self.field_dropout <= 1.0:
            raise ValueError("缺失辅助输入的训练概率须在 [0, 1] 之内")
        if self.history_turns < 1:
            raise ValueError("历史轮数须为正数")


def load_split(directory: Path, split: str) -> list[dict]:
    """读取开发分片，并校验逐行的切分归属。"""
    if split not in ("train", "val"):
        raise ValueError("训练管线只接受 train 或 val")
    with (Path(directory) / f"{split}.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows or any(row["split"] != split for row in rows):
        raise ValueError("分片为空或混入其他切分的记录")
    return rows


def _token_ids(text: str, config: NeuralConfig) -> list[int]:
    """把相邻字符和单字统一编码，截断时保留首尾语气信息。"""
    chars = "".join(unicodedata.normalize("NFKC", text).lower().split())
    features = []
    for index, char in enumerate(chars):
        features.append(char)
        if index:
            features.append(chars[index - 1 : index + 1])
    if len(features) > config.max_tokens:
        head = config.max_tokens // 2
        features = features[:head] + features[-(config.max_tokens - head) :]
    return [1 + zlib.crc32(word.encode("utf-8")) % (config.buckets - 1) for word in features]


def _is_previous_turn(previous: dict, row: dict) -> bool:
    """只延续同一场次、同一时间线中相邻的原始行。"""
    return (
        bool(row.get("scene_id"))
        and row["scene_id"] == previous.get("scene_id")
        and bool(row.get("timeline_group"))
        and row["timeline_group"] == previous.get("timeline_group")
        and isinstance(previous.get("turn_index"), int)
        and row.get("turn_index") == previous["turn_index"] + 1
        and row.get("split") == previous.get("split")
    )


def input_fields(rows: list[dict], config: NeuralConfig) -> Iterator[tuple[str, str, str, str]]:
    """依次给出当前台词、舞台提示、同场前一句及角色；所有编码器使用相同白名单。"""
    previous: dict = {}
    past_lines = []
    for row in rows:
        stage = row.get("stage_direction", "")
        cue = row.get("acting_cue", "")
        if cue and cue not in stage:
            stage = f"{cue} {stage}"
        if config.context and _is_previous_turn(previous, row):
            past_lines.append(previous.get("utterance", ""))
            past_lines = past_lines[-config.history_turns :]
        else:
            past_lines.clear()
        # 编码器截断长文本时优先保留最近的发言。
        history = "\n".join(reversed(past_lines))
        role = row.get("speaker_name", "")
        addressee = row.get("addressee_name", "")
        participants = f"{role}>{addressee}" if role or addressee else ""
        yield row["utterance"], stage if config.cues else "", history, participants
        previous = row


def encode_inputs(rows: list[dict], config: NeuralConfig) -> Tensor:
    """按原始顺序编码四路可观测信息，返回 B × 4 × L 的 CPU 张量。"""
    if config.encoder == "deberta":
        raise ValueError("冻结编码器须使用 build_input_encoder")
    encoded = torch.zeros((len(rows), 4, config.max_tokens), dtype=torch.long)
    for index, fields in enumerate(input_fields(rows, config)):
        for field, value in enumerate(fields):
            ids = _token_ids(value, config)
            if ids:
                encoded[index, field, : len(ids)] = torch.tensor(ids, dtype=torch.long)
    return encoded


def encode_targets(rows: list[dict]) -> dict[str, Tensor]:
    """构造监督张量，V/A 和九维评价保持项目契约的原始量纲。"""
    targets = {
        "va": torch.tensor(
            [[r["speaker_valence"], r["speaker_arousal"]] for r in rows], dtype=torch.float32
        ),
        "appraisal": torch.tensor(
            [[r["appraisal"][k] for k in APPRAISAL_KEYS] for r in rows], dtype=torch.float32
        ),
    }
    for task, names in CLASS_LABELS.items():
        targets[task] = torch.tensor(
            [names.index(r[f"speaker_{task}"]) for r in rows], dtype=torch.long
        )
    return targets


class LeiyuNetwork(nn.Module):
    """字符及双字嵌入按输入路分别汇总，经过共享感知层后独立回归或分类。"""

    def __init__(self, config: NeuralConfig, pretrained_width: int = 768):
        super().__init__()
        self.config = config
        width = config.width
        self.pretrained = config.encoder == "deberta"
        if not self.pretrained:
            self.embedding = nn.Embedding(config.buckets, width, padding_idx=0)
        input_width = pretrained_width if self.pretrained else width
        self.field_attention = config.encoder == "attention"
        if self.field_attention:
            self.field_embedding = nn.Parameter(torch.zeros(4, width))
            self.qkv = nn.Linear(width, 3 * width)
            self.attention_projection = nn.Linear(width, width)
        self.shared = nn.Sequential(
            nn.LayerNorm(4 * input_width),
            nn.Dropout(config.dropout),
            nn.Linear(4 * input_width, width),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        self.regression = nn.Linear(width, 2 + len(APPRAISAL_KEYS))
        self.classifiers = nn.ModuleDict(
            {task: nn.Linear(width, len(names)) for task, names in CLASS_LABELS.items()}
        )
        bounds = torch.tensor(list(APPRAISAL_RANGES.values()))
        self.register_buffer("appraisal_low", bounds[:, 0])
        self.register_buffer("appraisal_span", bounds[:, 1] - bounds[:, 0])

    def forward(self, ids: Tensor) -> dict[str, Tensor]:
        """输出每项任务的原始量纲或分类 logits；零填充不贡献嵌入。"""
        if self.pretrained:
            fields = ids
        else:
            counts = ids.ne(0).sum(dim=-1, keepdim=True).clamp_min(1)
            fields = self.embedding(ids).sum(dim=2) / counts.sqrt()
        if self.field_attention:
            # 四路信息各作一个 token；段嵌入保留台词、神态、历史与角色的身份。
            batch = ids.shape[0]
            parts = self.qkv(fields + self.field_embedding).reshape(batch, 4, 3, 4, -1)
            query, key, value = parts.permute(2, 0, 3, 1, 4).unbind(0)
            attended = F.scaled_dot_product_attention(query, key, value)
            fields = fields + self.attention_projection(attended.transpose(1, 2).reshape_as(fields))
        hidden = self.shared(fields.flatten(1))
        raw = self.regression(hidden).float()
        return {
            "va": raw[:, :2].tanh(),
            "appraisal": self.appraisal_low + self.appraisal_span * raw[:, 2:].sigmoid(),
            **{task: head(hidden) for task, head in self.classifiers.items()},
        }
