"""核对双读数候选的尺度、逐轮配对及权重重载，并验证回调处于原感知门控内。"""

from dataclasses import asdict, replace

import pytest

torch = pytest.importorskip("torch", minversion="2.6")

from vivy_neural.core.runtime import build_initial_state, load_kernel_config  # noqa: E402
from vivy_neural.core.state import APPRAISAL_RANGES, Appraisal, InteractionEvent  # noqa: E402
from vivy_neural.modules.leiyu_fusion import (  # noqa: E402
    ReadingFusion,
    fused_readings,
    load_candidate,
    load_fusion,
)
from vivy_neural.modules.leiyu_neural import LeiyuNetwork, NeuralConfig  # noqa: E402
from vivy_neural.utils.paths import DEFAULT_V2_CONFIG  # noqa: E402


def reading(key, value):
    return {
        "turn_id": key,
        "speaker_valence": value * 2 - 1,
        "speaker_arousal": value * 2 - 1,
        "speaker_intent": "clarify",
        "speaker_emotion": "sad",
        "appraisal": {k: lo + (hi - lo) * value for k, (lo, hi) in APPRAISAL_RANGES.items()},
    }


def test_convex_scales_and_row_alignment():
    model = ReadingFusion()
    a, b = reading("a", 0), reading("a", 1)
    result = fused_readings(model, [a], [b])[0]
    assert result["speaker_valence"] == result["speaker_arousal"] == 0
    assert result["appraisal"] == reading("a", 0.5)["appraisal"]
    assert [result["speaker_intent"], result["speaker_emotion"]] == ["clarify", "sad"]
    with pytest.raises(ValueError):
        fused_readings(model, [a], [reading("b", 1)])
    with pytest.raises(ValueError):
        fused_readings(model, [a, a], [b, b])
    with pytest.raises(ValueError):
        fused_readings(model, [dict(a, speaker_valence=float("nan"))], [b])


def test_teacher_classes_use_zero_classifier_parameters(tmp_path):
    model = ReadingFusion("teacher")
    assert sum(p.numel() for p in model.parameters()) == 44
    path = tmp_path / "teacher.pt"
    torch.save({"fusion_state": model.state_dict(), "fusion_classification": "teacher"}, path)
    loaded = load_fusion(path, "cpu")
    neural = [reading("a", 0)]
    teacher = [dict(reading("a", 1), speaker_intent="celebrate", speaker_emotion="happy")]
    first = fused_readings(loaded, neural, teacher)[0]
    assert first["speaker_intent"] == "celebrate" and first["speaker_emotion"] == "happy"
    assert first["speaker_valence"] == 0


@pytest.mark.parametrize("classification", ["learned", "teacher"])
def test_packaged_candidate_calibrates_only_eligible_evidence(tmp_path, classification):
    spec = NeuralConfig(buckets=32, width=8)
    net, fusion = LeiyuNetwork(spec), ReadingFusion(classification)
    with torch.no_grad():
        for v in net.parameters():
            v.zero_()
    path = tmp_path / "model.pt"
    torch.save(
        {
            "config": asdict(spec),
            "state_dict": net.state_dict(),
            **({"fusion_classification": "teacher"} if classification == "teacher" else {}),
            "fusion_state": fusion.state_dict(),
        },
        path,
    )
    assert torch.equal(load_fusion(path, "cpu").gate_weight, fusion.gate_weight)
    step = load_candidate(path, device="cpu")
    cfg = load_kernel_config(DEFAULT_V2_CONFIG)
    state = build_initial_state(cfg)
    event = InteractionEvent("a", "2026-12-08T10:00Z", text="我有点害怕")
    app = Appraisal(confidence=0.6, vulnerability=0.2, evidence_spans=("有点害怕",))
    updated, trace = step(state, event, app, cfg)
    assert trace.appraisal.vulnerability == pytest.approx(0.2 + 0.4 * (0.5 - 0.2) / 2)
    assert step(updated, event, app, cfg)[0] == updated
    other = replace(app, target="third_party")
    assert step(state, event, other, cfg)[1].appraisal.vulnerability == other.vulnerability
