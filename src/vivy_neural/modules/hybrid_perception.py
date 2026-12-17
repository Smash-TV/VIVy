"""用《雷雨》感知器校准真实发言中的突发与脆弱线索，再调用纯函数人格内核。

神经头刻画说话者及其眼前情境；角色自身的 V/A 和行为始终由连续动力学与 CAPS 推进。
此候选只接收事件原文及独立感知器已经给出的评价，无原文的实证序列沿用原推进器。
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import torch

from vivy_neural.core.runtime import step_personality
from vivy_neural.core.state import (
    Appraisal,
    InteractionEvent,
    PersonalityState,
    StepTrace,
    parse_iso_timestamp,
)
from vivy_neural.modules.leiyu_neural import APPRAISAL_KEYS
from vivy_neural.modules.leiyu_pretrained import restore_perception


def load_candidate(
    checkpoint: Path,
    *,
    device: str = "cpu",
    blend: float = 0.25,
    calibrate: Callable[[str, float, float], float] | None = None,
) -> Callable[
    [PersonalityState, InteractionEvent, Appraisal, dict], tuple[PersonalityState, StepTrace]
]:
    """加载仅包含配置和张量的 checkpoint，返回可替换 step_personality 的候选入口。"""
    if not 0.0 <= blend <= 1.0:
        raise ValueError("神经混合权重必须位于 [0, 1]")
    model, encode = restore_perception(checkpoint, device)
    names = ("unexpectedness", "vulnerability")
    indices = [APPRAISAL_KEYS.index(name) for name in names]

    @torch.inference_mode()
    def step(
        state: PersonalityState, event: InteractionEvent, appraisal: Appraisal, config: dict
    ) -> tuple[PersonalityState, StepTrace]:
        app = appraisal.validated()
        weight = blend * (1.0 - app.confidence)
        if (
            weight
            and app.target == "user"
            and not app.abstain
            and app.confidence > 0.05
            and any(0.0 < getattr(app, name) < 1.0 for name in names)
            and event.event_id not in state.processed_event_ids
            and (
                state.last_occurred_at is None
                or parse_iso_timestamp(event.occurred_at)
                >= parse_iso_timestamp(state.last_occurred_at)
            )
            and isinstance(event.text, str)
            and any(
                span.strip() and span in event.text and re.search(r"[\u3400-\u9fff]", span)
                for span in app.evidence_spans
            )
        ):
            # 实际对话没有剧本舞台指示。保留空路，避免捏造神态或带入其他关系的历史。
            ids = encode([{"utterance": event.text}])
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=torch.device(device).type == "cuda"
            ):
                proposals = model(ids)["appraisal"][0, indices].tolist()
            if all(math.isfinite(value) for value in proposals):
                updates = {}
                for name, proposal in zip(names, proposals):
                    observed = getattr(app, name)
                    if 0.0 < observed < 1.0:
                        if calibrate is not None:
                            proposal = calibrate(name, observed, proposal)
                            if not math.isfinite(proposal) or not 0 <= proposal <= 1:
                                continue
                        updates[name] = observed + weight * (proposal - observed)
                app = replace(app, **updates)
        return step_personality(state, event, app, config)

    return step
