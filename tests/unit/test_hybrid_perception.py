"""用合成权重和中文发言验证神经感知校准、证据要求及纯函数推进语义。"""

from dataclasses import asdict, replace

import pytest

torch = pytest.importorskip("torch", minversion="2.6")

from vivy_neural.core.runtime import (  # noqa: E402
    build_initial_state,
    load_kernel_config,
    step_personality,
)
from vivy_neural.core.state import Appraisal, InteractionEvent  # noqa: E402
from vivy_neural.modules.hybrid_perception import load_candidate  # noqa: E402
from vivy_neural.modules.leiyu_neural import LeiyuNetwork, NeuralConfig  # noqa: E402
from vivy_neural.utils.paths import DEFAULT_V2_CONFIG  # noqa: E402


@pytest.fixture
def candidate_case(tmp_path):
    spec = NeuralConfig(buckets=32, width=8)
    model = LeiyuNetwork(spec)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    path = tmp_path / "synthetic.pt"
    torch.save({"config": asdict(spec), "state_dict": model.state_dict()}, path)
    config = load_kernel_config(DEFAULT_V2_CONFIG)
    state = build_initial_state(config)
    event = InteractionEvent("one", "2026-12-08T20:00:00+08:00", text="我突然很想哭。")
    app = Appraisal(
        confidence=0.6, unexpectedness=0.2, vulnerability=0.8, evidence_spans=("很想哭",)
    )
    return load_candidate(path, device="cpu"), state, event, app, config


def test_only_supported_appraisals_change_before_authoritative_step(candidate_case):
    step, state, event, app, config = candidate_case
    result, trace = step(state, event, app, config)
    assert trace.appraisal.unexpectedness == pytest.approx(0.23)
    assert trace.appraisal.vulnerability == pytest.approx(0.77)
    assert replace(trace.appraisal, unexpectedness=0.2, vulnerability=0.8) == app
    assert (result, trace) == step_personality(state, event, trace.appraisal, config)
    _, trace_zero = step(state, event, replace(app, unexpectedness=0.0, vulnerability=1.0), config)
    assert trace_zero.appraisal.unexpectedness == 0.0
    assert trace_zero.appraisal.vulnerability == 1.0


@pytest.mark.parametrize(
    "changes",
    [
        {"evidence_spans": ()},
        {"evidence_spans": ("没说过",)},
        {"confidence": 1.0},
        {"confidence": 0.05},
        {"abstain": True},
        {"target": "third_party"},
        {"target": "relationship"},
        {"target": "self"},
        {"target": "task"},
    ],
)
def test_candidate_matches_original_outside_scope(candidate_case, changes):
    step, state, event, app, config = candidate_case
    changed = replace(app, **changes)
    assert step(state, event, changed, config) == step_personality(state, event, changed, config)


def test_duplicate_and_late_traces_equal_original(candidate_case):
    step, state, event, app, config = candidate_case
    committed, _ = step(state, event, app, config)
    for other in (event, replace(event, event_id="old", occurred_at="2026-12-08T10:00:00Z")):
        assert step(committed, other, app, config) == step_personality(
            committed, other, app, config
        )
