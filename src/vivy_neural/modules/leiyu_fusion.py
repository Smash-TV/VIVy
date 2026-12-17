"""《雷雨》双来源感知融合。输入均为同一轮的独立预测，连续坐标与标签是对发言者的观测。"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from vivy_neural.core.state import APPRAISAL_RANGES
from vivy_neural.modules.hybrid_perception import load_candidate as load_perception_candidate
from vivy_neural.modules.leiyu_neural import APPRAISAL_KEYS, EMOTIONS, INTENTS

FIELDS = ("speaker_valence", "speaker_arousal", *APPRAISAL_KEYS)
BOUNDS = ((-1, 1), (-1, 1), *APPRAISAL_RANGES.values())
LABELS = {"intent": INTENTS, "emotion": EMOTIONS}


def encode_readings(rows: list[dict], device: str):
    """保留每种来源的原尺度读数及两个名义类别，不使用文本 ID、场次或标注来源。"""
    readings = torch.tensor(
        [
            [
                r["speaker_valence"],
                r["speaker_arousal"],
                *(r["appraisal"][k] for k in APPRAISAL_KEYS),
            ]
            for r in rows
        ],
        device=device,
        dtype=torch.float32,
    )
    limits = readings.new_tensor(BOUNDS)
    if not (readings.isfinite() & (readings >= limits[:, 0]) & (readings <= limits[:, 1])).all():
        raise ValueError("来源读数含非有限值或越界值")
    normalized = (readings - limits[:, 0]) / (limits[:, 1] - limits[:, 0])
    classes = {
        task: torch.tensor([labels.index(r["speaker_" + task]) for r in rows], device=device)
        for task, labels in LABELS.items()
    }
    features = torch.cat(
        [normalized - 0.5, *(F.one_hot(classes[k], len(v)).float() for k, v in LABELS.items())],
        dim=1,
    )
    return normalized, features, classes


class ReadingFusion(nn.Module):
    """逐维学习有界混合系数，并用两个来源的读数和类别预测发言者的意图与情绪。"""

    def __init__(self, classification: str = "learned"):
        super().__init__()
        if classification not in ("learned", "teacher"):
            raise ValueError("未知的融合分类来源")
        self.gate_weight = nn.Parameter(torch.zeros(len(FIELDS), 3))
        self.gate_bias = nn.Parameter(torch.zeros(len(FIELDS)))
        features = 2 * (len(FIELDS) + len(INTENTS) + len(EMOTIONS))
        self.classifiers = nn.ModuleDict()
        if classification == "learned":
            self.classifiers.update({k: nn.Linear(features, len(v)) for k, v in LABELS.items()})
        # 起始时两份离散判断各投一票；梯度只学对等权票的修正。
        for layer in self.classifiers.values():
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def continuous(self, neural: Tensor, teacher: Tensor, indices=slice(None)):
        features = torch.stack((neural - 0.5, teacher - 0.5, (neural - teacher).abs()), dim=-1)
        gate = (self.gate_bias[indices] + (self.gate_weight[indices] * features).sum(-1)).sigmoid()
        return torch.lerp(teacher, neural, gate)

    def forward(self, neural, teacher):
        if not self.classifiers:
            classes = {k: F.one_hot(teacher[2][k], len(v)) for k, v in LABELS.items()}
            return self.continuous(neural[0], teacher[0]), classes
        vector = torch.cat((neural[1], teacher[1]), dim=-1)
        logits = {}
        for task, labels in LABELS.items():
            votes = F.one_hot(neural[2][task], len(labels)) + F.one_hot(
                teacher[2][task], len(labels)
            )
            logits[task] = self.classifiers[task](vector).float() + 1.5 * votes
        return self.continuous(neural[0], teacher[0]), logits


@torch.inference_mode()
def fused_readings(
    model: ReadingFusion, neural_rows: list[dict], teacher_rows: list[dict]
) -> list[dict]:
    """两份读数须覆盖相同、有序且唯一的 turn_id；只从两者的预测字段生成新读数。"""
    ids = [row["turn_id"] for row in neural_rows]
    if not ids or len(ids) != len(set(ids)) or ids != [r["turn_id"] for r in teacher_rows]:
        raise ValueError("双来源融合需要同一批且同序的独立预测")
    device = next(model.parameters()).device
    combined, logits = model(
        encode_readings(neural_rows, device), encode_readings(teacher_rows, device)
    )
    limits = combined.new_tensor(BOUNDS)
    values = (limits[:, 0] + combined * (limits[:, 1] - limits[:, 0])).cpu().tolist()
    labels = {k: [LABELS[k][i] for i in v.argmax(1).tolist()] for k, v in logits.items()}
    return [
        {
            "turn_id": row_id,
            "speaker_valence": vec[0],
            "speaker_arousal": vec[1],
            "appraisal": dict(zip(APPRAISAL_KEYS, vec[2:])),
            **{"speaker_" + task: names[i] for task, names in labels.items()},
        }
        for i, (row_id, vec) in enumerate(zip(ids, values))
    ]


def load_fusion(checkpoint: Path, device: str = "cpu") -> ReadingFusion:
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = ReadingFusion(saved.get("fusion_classification", "learned"))
    model.load_state_dict(saved["fusion_state"])
    return model.to(device).eval()


def load_candidate(checkpoint: Path, *, device: str = "cpu"):
    """运行器只迁移有原文证据的突发和脆弱两维，沿用置信度衰减与原 CAPS 推进器。"""
    model = load_fusion(checkpoint, "cpu")

    def calibrate(field: str, observed: float, proposal: float) -> float:
        return model.continuous(
            torch.tensor(proposal), torch.tensor(observed), FIELDS.index(field)
        ).item()

    return load_perception_candidate(checkpoint, device=device, blend=1.0, calibrate=calibrate)
