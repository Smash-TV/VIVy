"""用原创短句对照神经校准前后的评价、连续状态及 CAPS 意图。全程离线。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from train_leiyu import fit_fusion, fit_network, load_scenes

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vivy_neural.core.runtime import build_initial_state, load_kernel_config, step_personality
from vivy_neural.core.state import InteractionEvent
from vivy_neural.modules.leiyu_fusion import load_candidate
from vivy_neural.modules.perception import parse_appraisal_json
from vivy_neural.utils.paths import DEFAULT_V2_CONFIG, PROJECT_ROOT


def example_candidate():
    """用三句原创台词练一轮，临时权重仅用于验证接口。"""
    data = PROJECT_ROOT / "tests" / "fixtures" / "neural"
    train, val = load_scenes(data)
    saved = fit_network(train, val, encoder="mean", device="cpu", epochs=1, batch=3)
    saved["fusion_state"] = fit_fusion(train, data / "oof.jsonl", data / "teacher.jsonl")
    saved["fusion_classification"] = "teacher"
    output = PROJECT_ROOT / "output"
    output.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=output) as folder:
        checkpoint = Path(folder) / "demo.pt"
        torch.save(saved, checkpoint)
        return load_candidate(checkpoint, device="cpu")


def compare(step):
    """两个分支从同一初态出发。模拟世界模型的独立评价只用本轮可核对的原话。"""
    config = load_kernel_config(DEFAULT_V2_CONFIG)
    state = build_initial_state(config)
    event = InteractionEvent(
        "demo", "2026-12-17T10:00:00+08:00", text="突然接到换组的通知，我有点慌。"
    )
    reading = {
        "target": "user",
        "goal_congruence": -0.4,
        "importance": 0.65,
        "unexpectedness": 0.8,
        "controllability": 0.45,
        "relational_safety": 0,
        "vulnerability": 0.6,
        "boundary_violation": 0,
        "help_request": 0,
        "confidence": 0.72,
        "abstain": False,
        "evidence_spans": ["突然接到换组的通知", "有点慌"],
    }
    app = parse_appraisal_json(json.dumps(reading), user_text=event.text)
    print(event.text)
    for label, run in (("原始评价", step_personality), ("神经校准", step)):
        _, trace = run(state, event, app, config)
        print(
            f"{label}  突发 {trace.appraisal.unexpectedness:.4f}  "
            f"脆弱 {trace.appraisal.vulnerability:.4f}  "
            f"效价 {trace.new_v:.4f}  唤醒 {trace.new_a:.4f}  "
            f"意图 {trace.plan.primary_intent}  调节 {trace.plan.regulation_strategy}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="可选，自备含融合门的权重文件")
    args = parser.parse_args()
    if args.checkpoint:
        step = load_candidate(args.checkpoint, device="cpu")
    else:
        print("使用三句合成训练样例和模拟读数。分数只用于检查流程。")
        step = example_candidate()
    compare(step)


if __name__ == "__main__":
    main()
