"""用合成事件检验连续层、关系隔离、CAPS 决策和边界门控。"""

import json
import math
from datetime import datetime, timedelta, timezone

from vivy_neural.core.runtime import (
    build_initial_state,
    compute_caps_and_plan,
    load_kernel_config,
    relax_affect_components,
    step_personality,
)
from vivy_neural.core.state import Appraisal, InteractionEvent
from vivy_neural.modules.perception import parse_appraisal_json
from vivy_neural.utils.paths import DEFAULT_V2_CONFIG


def test_time_subdivision_exact_invariance() -> None:
    """验证双指数松弛严格满足连续时间马尔可夫分段不变性：12h 一步计算 == 12 次 1h 分步计算。"""
    cfg = load_kernel_config(DEFAULT_V2_CONFIG)
    st0 = build_initial_state(cfg)
    ev = InteractionEvent(
        event_id="ev_shock",
        occurred_at="2026-08-01T10:00:00+08:00",
        text="突发重大事件",
    )
    app = Appraisal(goal_congruence=-0.85, importance=0.90, unexpectedness=0.80, vulnerability=0.70)
    st1, _ = step_personality(st0, ev, app, cfg)

    # 一次性推进 12 小时松弛
    fv_one, sv_one, fa_one, sa_one, v_one, a_one = relax_affect_components(
        st1.affect, st1.params, cfg["dynamics"], 12.0, 0.12, 0.02
    )

    # 拆成 12 段每段 1 小时逐步松弛
    curr_aff = st1.affect
    for _ in range(12):
        fv_s, sv_s, fa_s, sa_s, v_s, a_s = relax_affect_components(
            curr_aff, st1.params, cfg["dynamics"], 1.0, 0.12, 0.02
        )
        curr_aff = type(curr_aff)(
            valence=v_s, arousal=a_s, fast_v=fv_s, slow_v=sv_s, fast_a=fa_s, slow_a=sa_s
        )

    assert math.isclose(fv_one, curr_aff.fast_v, abs_tol=1e-12)
    assert math.isclose(sv_one, curr_aff.slow_v, abs_tol=1e-12)
    assert math.isclose(fa_one, curr_aff.fast_a, abs_tol=1e-12)
    assert math.isclose(sa_one, curr_aff.slow_a, abs_tol=1e-12)
    assert math.isclose(v_one, v_s, abs_tol=1e-12)
    assert math.isclose(a_one, a_s, abs_tol=1e-12)


def test_idempotency_abstain_bounds_and_scope_isolation() -> None:
    """验证重复事件幂等、弃权不更新、200 轮高压冲击不越界及跨关系安全预期零泄漏。"""
    cfg = load_kernel_config(DEFAULT_V2_CONFIG)
    state = build_initial_state(cfg)
    orig_params = state.params

    base_time = datetime(2026, 8, 1, 9, 0, tzinfo=timezone(timedelta(hours=8)))
    ev1 = InteractionEvent(
        event_id="e1", occurred_at=base_time.isoformat(), relationship_id="user_a"
    )
    app_attack = Appraisal(
        goal_congruence=-0.8,
        importance=0.85,
        unexpectedness=0.7,
        relational_safety=-0.9,
        boundary_violation=0.95,
    )
    st_after_1, tr1 = step_personality(state, ev1, app_attack, cfg)
    assert tr1.status == "committed"
    assert st_after_1.turn_count == 1

    # 同一 event_id 重复提交必须完全幂等
    st_dup, tr_dup = step_personality(st_after_1, ev1, app_attack, cfg)
    assert tr_dup.status == "duplicate_noop"
    assert st_dup == st_after_1

    # abstain=True 必须不改变状态且不推进时间戳
    ev_abs = InteractionEvent(
        event_id="e_abs",
        occurred_at=(base_time + timedelta(hours=2)).isoformat(),
        relationship_id="user_a",
    )
    st_abs, tr_abs = step_personality(
        st_after_1, ev_abs, Appraisal(abstain=True, confidence=0.0), cfg
    )
    assert tr_abs.status == "abstain_noop"
    assert st_abs == st_after_1

    # 对 user_a 的连续高压攻击不污染 user_b 的关系安全感，且 200 轮不越界、慢参数只读不变
    cur = st_after_1
    for i in range(2, 202):
        ev_i = InteractionEvent(
            event_id=f"e_{i}",
            occurred_at=(base_time + timedelta(minutes=i)).isoformat(),
            relationship_id="user_a",
        )
        cur, _ = step_personality(cur, ev_i, app_attack, cfg)
        assert -1.0 <= cur.affect.valence <= 1.0
        assert -1.0 <= cur.affect.arousal <= 1.0

    assert cur.params == orig_params
    assert "user_b" not in cur.relational_security_map
    assert cur.relational_security_map["user_a"] < 0.35


def test_valence_integrated_caps_causality_and_hard_boundary_gate() -> None:
    """验证固定情境评价下改变 V/A 会因果改变 CAPS 决策与表达强度，但绝不突破安全硬边界。"""
    cfg = load_kernel_config(DEFAULT_V2_CONFIG)
    st = build_initial_state(cfg)

    ambig_app = Appraisal(
        goal_congruence=0.10,
        importance=0.45,
        unexpectedness=0.20,
        controllability=0.50,
        vulnerability=0.35,
    )
    low_aff = st.affect.__class__(valence=-0.65, arousal=-0.20)
    high_aff = st.affect.__class__(valence=0.68, arousal=0.55)

    _, plan_neg = compute_caps_and_plan(st.params, low_aff, ambig_app, 0.6, 0.12, 0.02, cfg["caps"])
    _, plan_pos = compute_caps_and_plan(
        st.params, high_aff, ambig_app, 0.6, 0.12, 0.02, cfg["caps"]
    )
    assert plan_neg.primary_intent == "comfort"
    assert plan_pos.primary_intent in {"celebrate", "engage_social"}
    assert plan_pos.expression_intensity > plan_neg.expression_intensity

    # 即使处于极高正效价状态，遭遇严重越界攻击时仍强制走 set_boundary + pause_or_boundary
    boundary_app = Appraisal(
        goal_congruence=-0.5, importance=0.8, relational_safety=-0.8, boundary_violation=0.88
    )
    _, plan_bound = compute_caps_and_plan(
        st.params, high_aff, boundary_app, 0.6, 0.12, 0.02, cfg["caps"]
    )
    assert plan_bound.primary_intent == "set_boundary"
    assert plan_bound.regulation_strategy == "pause_or_boundary"


def test_appraisal_uses_current_evidence_and_isolates_reported_speech():
    """拒收无引文和重复字段，转述中的威胁不计入角色与当前用户的关系。"""
    text = "她说对方逼她留下。"
    data = {
        **vars(Appraisal(target="third_party", relational_safety=-1, boundary_violation=0.9)),
        "evidence_spans": ["逼她留下", "另一句话"],
    }
    raw = json.dumps(data)
    parsed = parse_appraisal_json(raw, user_text=text)
    assert not parsed.abstain
    assert parsed.evidence_spans == ("逼她留下",)
    assert parsed.relational_safety == parsed.boundary_violation == 0
    assert parse_appraisal_json(raw, user_text="今天晴天。").abstain
    assert parse_appraisal_json('{"target":"user",' + raw[1:], user_text=text).abstain
