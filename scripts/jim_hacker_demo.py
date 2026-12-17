"""离线重放哈克大臣的四轮短剧。默认用已缓存的神经校准值，也可用本地权重复核。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vivy_neural.core.runtime import (
    build_initial_state,
    load_kernel_config,
    step_personality,
)
from vivy_neural.core.state import InteractionEvent
from vivy_neural.modules.perception import parse_appraisal_json
from vivy_neural.utils.paths import DEFAULT_V2_CONFIG, PROJECT_ROOT

SCENE = PROJECT_ROOT / "configs" / "jim_hacker_demo.json"
FIELDS = ("unexpectedness", "vulnerability")
INTENTS = {"celebrate": "庆祝", "clarify": "澄清", "comfort": "安慰", "assist": "协助"}


def verified_candidate(checkpoint, expected):
    """先核对权重摘要，通过后才加载可选的神经依赖。"""
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != expected:
        raise ValueError("权重 SHA-256 与短剧记录不一致")
    from vivy_neural.modules.leiyu_fusion import load_candidate

    return load_candidate(checkpoint, device="cpu")


def replay(scene, checkpoint=None):
    """状态逐轮传递。第四轮对照复用同一输入与校准结果，只去掉前三轮经历。"""
    if len(scene["turns"]) != 4:
        raise ValueError("短剧需要四轮完整对话")
    candidate = (
        verified_candidate(checkpoint, scene["checkpoint_sha256"])
        if checkpoint
        else None
    )
    config = load_kernel_config(DEFAULT_V2_CONFIG)
    initial = build_initial_state(
        config,
        {
            "character_id": "jim_hacker",
            "character_name": "Jim Hacker",
            "persona_summary": "英国大臣吉姆·哈克",
            "home_timezone": "Europe/London",
        },
    )
    state = initial
    traces = []
    for index, row in enumerate(scene["turns"], 1):
        event = InteractionEvent(
            f"office-{index}", row["occurred_at"], "secretary", row["secretary"]
        )
        app = parse_appraisal_json(json.dumps(row["appraisal"]), user_text=event.text)
        if (
            app.abstain
            or app.target != "user"
            or not 0.05 < app.confidence < 1
            or not all(0 < getattr(app, key) < 1 for key in FIELDS)
            or not any(
                span in event.text and re.search(r"[\u3400-\u9fff]", span)
                for span in app.evidence_spans
            )
        ):
            raise ValueError(f"第 {index} 轮评价或引文不符合神经校准条件")
        cached = row["calibrated"]
        if set(cached) != set(FIELDS) or not all(
            type(value) in (float, int) and 0 <= value <= 1 for value in cached.values()
        ):
            raise ValueError(f"第 {index} 轮校准缓存无效")
        if candidate is None:
            state, trace = step_personality(
                state, event, replace(app, **cached), config
            )
        else:
            state, trace = candidate(state, event, app, config)
            for key in FIELDS:
                if not math.isclose(
                    getattr(trace.appraisal, key), cached[key], abs_tol=1e-4
                ):
                    raise ValueError(f"第 {index} 轮 {key} 重算与缓存不符")
        if trace.status != "committed":
            raise ValueError(f"第 {index} 轮未提交，状态为 {trace.status}")
        traces.append(trace)
    _, isolated = step_personality(initial, event, traces[-1].appraisal, config)
    return traces, isolated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, help="用指定融合权重在 CPU 上重新校准"
    )
    args = parser.parse_args()
    scene = json.loads(SCENE.read_text(encoding="utf-8"))
    try:
        traces, isolated = replay(scene, args.checkpoint)
    except (ValueError, OSError, ImportError) as error:
        parser.error(str(error))
    mode = "神经校准已在 CPU 重算并核对缓存" if args.checkpoint else "回放神经校准缓存"
    print(
        f"《{scene['title']}》  台词和初始评价均为预设。{mode}，V/A 和 CAPS 意图实时计算。"
    )
    for row, trace in zip(scene["turns"], traces):
        intent = trace.plan.primary_intent
        print(f"\n{row['occurred_at'][11:16]}  秘书  {row['secretary']}")
        print(f"哈克  {row['jim']}")
        print(
            f"效价 {trace.new_v:+.4f}  唤醒 {trace.new_a:+.4f}  CAPS 意图 {INTENTS.get(intent, intent)}"
        )
    last = traces[-1]
    print(f"\n第四轮沿用前三轮状态  V/A ({last.new_v:+.4f}, {last.new_a:+.4f})")
    print(f"只从初态处理第四轮    V/A ({isolated.new_v:+.4f}, {isolated.new_a:+.4f})")


if __name__ == "__main__":
    main()
