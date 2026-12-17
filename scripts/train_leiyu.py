"""离线训练多任务感知器，可用逐场留出预测和自备教师读数拟合融合门。

字符模型只需 PyTorch。LoRA 另需 Transformers 和校验过的本地快照。
仅从 train 学习参数，按 val 专项分选取感知器，不读取正式测试分片。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from datetime import date
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vivy_neural.modules.leiyu_fusion import BOUNDS, ReadingFusion, encode_readings
from vivy_neural.modules.leiyu_lora import AdaptedEncoder
from vivy_neural.modules.leiyu_neural import (
    CLASS_LABELS,
    LeiyuNetwork,
    NeuralConfig,
    encode_inputs,
    encode_targets,
    load_split,
)
from vivy_neural.utils.paths import LEIYU_LABELED_DIR, build_model_artifact_paths

FUSION_EPOCHS = 120


def load_scenes(directory):
    """轮次编号须全局唯一，任意场次只能属于一个分片。"""
    train = load_split(directory, "train")
    val = load_split(directory, "val")
    ids = [row["turn_id"] for row in train + val]
    if not all(ids) or len(set(ids)) != len(ids):
        raise ValueError("轮次编号缺失或重复")
    if any(not row["scene_id"] for row in train + val) or {r["scene_id"] for r in train} & {
        r["scene_id"] for r in val
    }:
        raise ValueError("场次编号缺失或训练与验证场次交叉")
    for rows in (train, val):
        encode_readings(rows, "cpu")  # 同步检查原量纲数值及类别是否合法。
    return train, val


def aligned_readings(path, train):
    """逐行核对训练分片与场次。读数是否真正来自逐场留出须由提供方保证。"""
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if len(rows) != len(train):
        raise ValueError("读数与训练轮次数不匹配")
    for row, expected in zip(rows, train):
        if any(row.get(key) != expected[key] for key in ("split", "scene_id", "turn_id")):
            raise ValueError("读数与训练分片、场次或轮次不匹配")
    return encode_readings(rows, "cpu")[0]


def fit_fusion(train, oof, teacher, *, encoder="mean", device="cpu", oof_epochs=14, batch=24):
    """仅拟合 11 个连续维度的 44 个参数。意图和情绪分类沿用教师判断。"""
    independent = aligned_readings(teacher, train)
    neural = (
        aligned_readings(oof, train)
        if oof is not None
        else scene_oof(train, encoder=encoder, device=device, epochs=oof_epochs, batch=batch)
    )
    actual = encode_readings(train, "cpu")[0]
    model = ReadingFusion("teacher")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.03, weight_decay=0.02)
    for _ in range(FUSION_EPOCHS):
        optimizer.zero_grad(set_to_none=True)
        loss = F.smooth_l1_loss(model.continuous(neural, independent), actual, beta=0.04)
        loss.backward()
        optimizer.step()
    return model.state_dict()


def multitask_loss(output, target, weights):
    """效价与唤醒同时考虑逐点误差和一致性相关系数，其余任务按固定权重叠加。"""
    pred, actual = output["va"], target["va"]
    left, right = pred - pred.mean(0), actual - actual.mean(0)
    denom = (
        left.square().mean(0) + right.square().mean(0) + (pred.mean(0) - actual.mean(0)).square()
    )
    concordance = 2 * (left * right).mean(0) / denom.clamp_min(1e-6)
    loss = F.smooth_l1_loss(pred, actual, beta=0.2) + 0.1 * (1 - concordance.mean())
    loss += F.smooth_l1_loss(output["appraisal"], target["appraisal"], beta=0.15)
    for task, scale in (("intent", 0.24), ("emotion", 0.24), ("regulation", 0.08)):
        loss += scale * F.cross_entropy(output[task].float(), target[task], weight=weights[task])
    return loss


@torch.inference_mode()
def validation_score(model, inputs, targets, batch):
    """对效价、唤醒、评价的 1 减归一化绝对误差与两项宏 F1 取平均。"""
    model.eval()
    batches = [model(chunk) for chunk in inputs.split(batch)]
    predictions = {k: torch.cat([b[k] for b in batches]) for k in targets}
    va_mae = (predictions["va"] - targets["va"]).abs().mean(0)
    spans = va_mae.new_tensor([high - low for low, high in BOUNDS[2:]])
    appraisal_mae = ((predictions["appraisal"] - targets["appraisal"]).abs() / spans).mean()
    score = (1 - va_mae / 2).sum() + (1 - appraisal_mae)
    for task in ("intent", "emotion"):
        actual = F.one_hot(targets[task], len(CLASS_LABELS[task]))
        predicted = F.one_hot(predictions[task].argmax(1), len(CLASS_LABELS[task]))
        hits = (actual * predicted).sum(0)
        score += (2 * hits / (actual + predicted).sum(0).clamp_min(1)).mean()
    return score.item() / 5


def prepare_network(rows, encoder, device):
    """按原顺序编码可观测输入。场次边界由 input_fields 隔离。"""
    torch.manual_seed(20261208)
    lora = encoder == "lora"
    config = NeuralConfig(encoder=encoder, rank=16, adapt_layers=12, width=128, dropout=0.2)
    model = (AdaptedEncoder(config) if lora else LeiyuNetwork(config)).to(device)
    inputs = model.encode(rows) if lora else encode_inputs(rows, config).to(device)
    return model, inputs


def snapshot(model):
    """只拷贝可训练网络和读出，LoRA 不拷贝冻结底座。"""
    state = model.adapter_state() if model.config.encoder == "lora" else model.state_dict()
    return {key: value.detach().to("cpu", copy=True) for key, value in state.items()}


def train_epochs(model, inputs, rows, epochs, batch):
    """每折独立计算类别权重与优化器状态，只接收允许训练的行。"""
    device = inputs.device
    y_train = {k: v.to(device) for k, v in encode_targets(rows).items()}
    weights = {
        task: y_train[task].bincount(minlength=len(labels)).float().clamp_min(1).pow(-0.3)
        for task, labels in CLASS_LABELS.items()
    }
    parameters = [p for p in model.parameters() if p.requires_grad]
    lr = 0.00045 if model.config.encoder == "lora" else 0.002
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=0.02)
    for epoch in range(1, epochs + 1):
        model.train()
        for indices in torch.randperm(len(rows), device=device).split(batch):
            optimizer.zero_grad(set_to_none=True)
            targets = {k: v[indices] for k, v in y_train.items()}
            loss = multitask_loss(model(inputs[indices]), targets, weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 2.0, error_if_nonfinite=True)
            optimizer.step()
        yield epoch


@torch.inference_mode()
def continuous_readings(model, inputs, batch):
    """直接取融合所需的 11 个连续量，返回与 encode_readings 一致的归一化尺度。"""
    model.eval()
    blocks = []
    for chunk in inputs.split(batch):
        out = model(chunk)
        blocks.append(torch.cat((out["va"], out["appraisal"]), dim=1))
    values = torch.cat(blocks).cpu()
    low, high = values.new_tensor(BOUNDS).T
    if not ((values >= low) & (values <= high)).all():
        raise ValueError("折外预测含非有限值或越界值")
    return (values - low) / (high - low)


def scene_oof(train, *, encoder, device, epochs, batch):
    """逐场留出。每折从同一初值训练固定轮数，预测写回原始行号。"""
    scenes = sorted({row["scene_id"] for row in train})
    if len(scenes) < 2 or any(row["split"] != "train" for row in train):
        raise ValueError("逐场留出至少需要两个训练场次，且只能使用 train 分片")
    model, inputs = prepare_network(train, encoder, device)
    initial = snapshot(model)
    readings = torch.empty(len(train), len(BOUNDS))
    for fold, scene in enumerate(scenes, 1):
        print(f"逐场留出 {fold}/{len(scenes)}，训练 {epochs} 轮")
        if encoder == "lora":
            model.load_adapter(initial)
        else:
            model.load_state_dict(initial)
        torch.manual_seed(20261208 + fold)
        fit = [i for i, row in enumerate(train) if row["scene_id"] != scene]
        held = [i for i, row in enumerate(train) if row["scene_id"] == scene]
        for _ in train_epochs(model, inputs[fit], [train[i] for i in fit], epochs, batch):
            pass  # 固定轮数，不按留出场次的标签选模。
        readings[held] = continuous_readings(model, inputs[held], batch)
    return readings


def fit_network(train, val, *, encoder, device, epochs, batch):
    """全训练集训练时才按验证专项分选模。"""
    model, x_train = prepare_network(train, encoder, device)
    x_val = model.encode(val) if encoder == "lora" else encode_inputs(val, model.config).to(device)
    y_val = {k: v.to(device) for k, v in encode_targets(val).items()}
    best, best_epoch = -1, 0
    for epoch in train_epochs(model, x_train, train, epochs, batch):
        score = validation_score(model, x_val, y_val, batch)
        if not math.isfinite(score):
            raise ValueError("验证专项分不是有限值")
        print(f"第 {epoch} 轮，验证专项分 {score:.6f}")
        if score > best:
            best, best_epoch = score, epoch
            best_weights = snapshot(model)
        if epoch - best_epoch >= 6:
            break
    return {"config": asdict(model.config), "state_dict": best_weights, "epoch": best_epoch}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=LEIYU_LABELED_DIR)
    parser.add_argument("--encoder", choices=("mean", "lora"), default="mean")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--version", type=int, default=1)
    parser.add_argument("--oof", type=Path, help="训练分片逐场留出的神经预测 JSONL")
    parser.add_argument("--oof-epochs", type=int, default=14, help="逐场留出每折训练轮数")
    parser.add_argument(
        "--teacher", type=Path, help="独立教师预测 JSONL，省略 --oof 时自动逐场留出"
    )
    args = parser.parse_args(argv)
    if min(args.epochs, args.oof_epochs, args.batch, args.version) < 1:
        parser.error("轮数、批量和版本号都必须为正数")
    if args.oof and not args.teacher:
        parser.error("使用 --oof 时需同时提供 --teacher")
    train, val = load_scenes(args.data)
    fusion = None
    if args.teacher:
        fusion = fit_fusion(
            train,
            args.oof,
            args.teacher,
            encoder=args.encoder,
            device=args.device,
            oof_epochs=args.oof_epochs,
            batch=args.batch,
        )
    saved = fit_network(
        train, val, encoder=args.encoder, device=args.device, epochs=args.epochs, batch=args.batch
    )
    if fusion is not None:
        saved.update(fusion_classification="teacher", fusion_state=fusion)
    directory, path = build_model_artifact_paths(
        "LeiyuFusion" if fusion is not None else "Leiyu",
        args.version,
        FUSION_EPOCHS if fusion is not None else saved["epoch"],
        is_lora=args.encoder == "lora",
        date_str=date.today().strftime("%Y%m%d"),
    )
    directory.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        torch.save(saved, stream)
    print(f"感知器最佳轮次 {saved['epoch']}，已保存到 {path}")
    return path


if __name__ == "__main__":
    main()
