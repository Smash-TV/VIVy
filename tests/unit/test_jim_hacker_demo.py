"""只用短剧配置核验连续重放、孤立对照与校准检查，不依赖 PyTorch。"""

import json
import runpy

import pytest

from vivy_neural.utils.paths import PROJECT_ROOT

DEMO = runpy.run_path(str(PROJECT_ROOT / "scripts" / "jim_hacker_demo.py"))


@pytest.fixture
def scene():
    return json.loads(DEMO["SCENE"].read_text(encoding="utf-8"))


def test_four_turns_and_fresh_start(scene):
    traces, isolated = DEMO["replay"](scene)
    assert [t.plan.primary_intent for t in traces] == [
        "celebrate",
        "clarify",
        "comfort",
        "assist",
    ]
    assert [t.new_v for t in traces] == pytest.approx(
        [0.401745, 0.2142, -0.192644, 0.154874]
    )
    assert [t.new_a for t in traces] == pytest.approx(
        [0.402919, 0.503477, 0.650455, 0.629131]
    )
    assert all(t.status == "committed" and t.plan.has_verbatim_evidence for t in traces)
    assert isolated.event_id == traces[-1].event_id == "office-4"
    assert isolated.appraisal == traces[-1].appraisal
    assert isolated.elapsed_hours == 0
    assert traces[-1].elapsed_hours == pytest.approx(0.45)
    assert (isolated.new_v, isolated.new_a) == pytest.approx((0.321061, 0.398529))


def test_reject_wrong_checkpoint_before_loading_model(scene):
    with pytest.raises(ValueError, match="SHA-256"):
        DEMO["replay"](scene, DEMO["SCENE"])


@pytest.mark.parametrize(
    "change", [{"target": "third_party"}, {"evidence_spans": ["不存在的引文"]}]
)
def test_reject_cache_without_current_speaker_evidence(scene, change):
    scene["turns"][1]["appraisal"].update(change)
    with pytest.raises(ValueError, match="第 2 轮评价或引文"):
        DEMO["replay"](scene)


def test_reject_mismatched_calibration(scene, monkeypatch):
    replay = DEMO["replay"]
    # 模拟重算时未做校准，确保程序没有偷偷采用缓存替代模型输出。
    monkeypatch.setitem(
        replay.__globals__, "verified_candidate", lambda *_: DEMO["step_personality"]
    )
    with pytest.raises(ValueError, match="unexpectedness 重算与缓存不符"):
        replay(scene, DEMO["SCENE"])
