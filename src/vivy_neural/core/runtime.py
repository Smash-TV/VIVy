"""第二版人格内核唯一纯函数运行器（Continuous RA + CAPS Reducer）。

用途：接收当前统一人格状态（PersonalityState）、交互事件（InteractionEvent）、
结构化情境评价（Appraisal）与配置字典，按连续时间双尺度松弛 + 昼夜节律基线更新
Russell 效价—唤醒（V/A）坐标，再驱动 CAPS 五类认知—情感单元选择行为意图与调节策略。
所有状态变更仅通过 step_personality 纯函数返回新状态副本，保证幂等与确定性重放。
依赖：Python 标准库（math、json、pathlib）与 vivy_neural.core.state。
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from datetime import timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from vivy_neural.core.dynamics import anchor_offsets, distribute_innovation, observe_anchor
from vivy_neural.core.state import (
    AffectState,
    Appraisal,
    BehaviorPlan,
    CapsActivation,
    InteractionEvent,
    PersonalityParameters,
    PersonalityState,
    StepTrace,
    clip_value,
    parse_iso_timestamp,
)


def load_kernel_config(path: Path) -> dict:
    """加载 JSON 格式的第二版人格内核配置。"""
    return json.loads(path.read_text(encoding="utf-8"))


def build_initial_state(config: dict, profile_override: dict | None = None) -> PersonalityState:
    """根据配置与可选角色覆盖项构建创世人格状态。"""
    raw_p = dict(config.get("parameters", {}))
    if profile_override:
        raw_p.update(profile_override)
    params = PersonalityParameters(**raw_p)
    mu_v, mu_a = compute_home_base(params, config["dynamics"], local_hour=12.0, use_circadian=False)
    return PersonalityState(
        config_version=str(config.get("config_version", "v2.0")),
        params=params,
        affect=AffectState(valence=round(mu_v, 6), arousal=round(mu_a, 6)),
    )


def compute_home_base(
    params: PersonalityParameters,
    dyn_cfg: dict,
    local_hour: float,
    use_circadian: bool = True,
) -> tuple[float, float]:
    """由 EAS 气质与可选 24 小时昼夜节律谐波计算当前时刻的 V/A 吸引子基线。"""
    base_v = float(dyn_cfg.get("base_valence", 0.12))
    base_a = float(dyn_cfg.get("base_arousal", 0.02))
    # EAS 气质独立映射：社交性推高积极基线，情绪性压低效价基线，活动性推高唤醒基线
    mu_v = (
        base_v
        + float(dyn_cfg.get("sociability_to_v", 0.18)) * (params.sociability - 0.5)
        - float(dyn_cfg.get("emotionality_to_v", 0.24)) * (params.emotionality - 0.5)
    )
    mu_a = base_a + float(dyn_cfg.get("activity_to_a", 0.26)) * (params.activity - 0.5)

    if use_circadian and dyn_cfg.get("circadian_enabled", True):
        amp_v = float(dyn_cfg.get("circadian_amp_v", 0.035))
        peak_v = float(dyn_cfg.get("circadian_peak_hour_v", 13.5))
        amp_a = float(dyn_cfg.get("circadian_amp_a", 0.085))
        peak_a = float(dyn_cfg.get("circadian_peak_hour_a", 14.0))
        mu_v += amp_v * math.cos(2.0 * math.pi * (local_hour - peak_v) / 24.0)
        mu_a += amp_a * math.cos(2.0 * math.pi * (local_hour - peak_a) / 24.0)

    return clip_value(mu_v, -0.55, 0.55), clip_value(mu_a, -0.55, 0.55)


def relax_affect_components(
    affect: AffectState,
    params: PersonalityParameters,
    dyn_cfg: dict,
    elapsed_hours: float,
    mu_v: float,
    mu_a: float,
) -> tuple[float, float, float, float, float, float]:
    """按连续流逝时间执行闭式双指数松弛，严格满足时间分段可加不变性。"""
    dt = max(0.0, float(elapsed_hours))
    # 情绪性越高，效价恢复半衰期越长（情绪惯性效应，Kuppens et al. 2010）
    inertia_scale = 1.0 + float(dyn_cfg.get("emotionality_inertia_gain", 0.45)) * (
        params.emotionality - 0.5
    )
    hf_v = max(0.05, float(dyn_cfg.get("hl_fast_v_h", 2.4)) * inertia_scale)
    hs_v = max(hf_v + 0.5, float(dyn_cfg.get("hl_slow_v_h", 28.0)) * inertia_scale)
    hf_a = max(0.05, float(dyn_cfg.get("hl_fast_a_h", 0.65)))
    hs_a = max(hf_a + 0.5, float(dyn_cfg.get("hl_slow_a_h", 18.0)))

    if not dyn_cfg.get("slow_mode_enabled", True):
        fv = affect.fast_v * (0.5 ** (dt / hf_v))
        sv = 0.0
        fa = affect.fast_a * (0.5 ** (dt / hf_a))
        sa = 0.0
    else:
        fv = affect.fast_v * (0.5 ** (dt / hf_v))
        sv = affect.slow_v * (0.5 ** (dt / hs_v))
        fa = affect.fast_a * (0.5 ** (dt / hf_a))
        sa = affect.slow_a * (0.5 ** (dt / hs_a))

    rec_v = clip_value(mu_v + fv + sv, -1.0, 1.0)
    rec_a = clip_value(mu_a + fa + sa, -1.0, 1.0)
    return fv, sv, fa, sa, rec_v, rec_a


def _bounded_drive(drive: float) -> float:
    """弱输入沿用 tanh，强输入用值与斜率都连续的有理尾部缓解边界驻留。"""
    knee = 0.5
    if abs(drive) <= knee:
        return math.tanh(drive)
    at_knee = math.tanh(knee)
    remaining = (1.0 - at_knee) / (1.0 + (1.0 + at_knee) * (abs(drive) - knee))
    return math.copysign(1.0 - remaining, drive)


def compute_appraisal_targets(
    app: Appraisal,
    params: PersonalityParameters,
    rel_security: float,
    mu_v: float,
    mu_a: float,
    app_cfg: dict,
) -> tuple[float, float]:
    """由情境评价与人格参数计算当轮事件驱动的目标效价与目标唤醒坐标。"""
    imp_boost = 0.40 + 0.60 * app.importance
    # 效价驱动：区分目标利害共振、关系安全感与边界侵犯（拒绝无原则讨好）
    drive_v = (
        float(app_cfg.get("w_v_congruence", 0.95)) * app.goal_congruence * imp_boost
        + float(app_cfg.get("w_v_rel_safety", 0.30)) * app.relational_safety
        - float(app_cfg.get("w_v_vulnerability", 0.32))
        * app.vulnerability
        * (1.0 - max(0.0, app.goal_congruence))
        - float(app_cfg.get("w_v_boundary", 0.95)) * app.boundary_violation
        + 0.10 * (rel_security - 0.5) * max(0.0, app.relational_safety)
    )
    sens_v = (
        params.pos_sensitivity
        if drive_v >= 0.0
        else params.neg_sensitivity * (0.80 + 0.50 * params.emotionality)
    )
    sig_v = _bounded_drive(params.affect_intensity * sens_v * drive_v)
    target_v = mu_v + (sig_v * (1.0 - mu_v) if sig_v >= 0.0 else abs(sig_v) * (-1.0 - mu_v))

    # 意外、高利害冲击和边界警觉推高激活，低可控疲惫与安全共处拉低激活。
    salience = abs(app.goal_congruence) * app.importance
    is_exhausted = (
        app.goal_congruence < -0.2
        and app.controllability < 0.35
        and app.unexpectedness < 0.15
        and app.help_request < 0.2
    )
    is_serene_safe = (
        app.goal_congruence >= 0.15
        and app.relational_safety >= 0.45
        and app.unexpectedness < 0.15
        and app.help_request < 0.2
        and app.boundary_violation < 0.1
    )
    low_energy_drag = (
        -0.82 * app.vulnerability * (1.0 - app.unexpectedness) if is_exhausted else 0.0
    )
    serene_soothing = (
        -0.52 * app.relational_safety * (1.0 - app.unexpectedness) if is_serene_safe else 0.0
    )
    eff_salience = 0.0 if (is_exhausted or is_serene_safe) else salience
    tense_alert = (
        0.42 * app.vulnerability * (1.0 - app.controllability)
        if (app.unexpectedness >= 0.15 or app.help_request >= 0.2)
        else 0.0
    )
    drive_a = (
        float(app_cfg.get("w_a_unexpected", 0.92))
        * app.unexpectedness
        * (0.45 + 0.55 * app.importance)
        + float(app_cfg.get("w_a_salience", 0.68)) * eff_salience
        + float(app_cfg.get("w_a_boundary", 0.72)) * app.boundary_violation
        + float(app_cfg.get("w_a_help", 0.24)) * app.help_request
        + tense_alert
        + low_energy_drag
        + serene_soothing
    )
    act_gain = 0.85 + 0.35 * params.activity
    sig_a = _bounded_drive(params.affect_intensity * act_gain * drive_a)
    target_a = mu_a + (sig_a * (1.0 - mu_a) if sig_a >= 0.0 else abs(sig_a) * (-1.0 - mu_a))
    return clip_value(target_v, -1.0, 1.0), clip_value(target_a, -1.0, 1.0)


def fuse_affect_impulse(
    fv: float,
    sv: float,
    fa: float,
    sa: float,
    mu_v: float,
    mu_a: float,
    target_v: float,
    target_a: float,
    app: Appraisal,
    dyn_cfg: dict,
) -> AffectState:
    """用与信号强度解耦的重要度门控凸组合融合事件冲击（消除第一版平方压缩与饱和卡死）。"""
    beta_f_base = float(dyn_cfg.get("beta_fast_base", 0.62))
    beta_f = clip_value(beta_f_base * (0.38 + 0.62 * app.importance) * app.confidence, 0.0, 0.88)

    slow_enabled = bool(dyn_cfg.get("slow_mode_enabled", True))
    beta_s_base = float(dyn_cfg.get("beta_slow_base", 0.28)) if slow_enabled else 0.0
    beta_s = clip_value(beta_s_base * (app.importance**1.4) * app.confidence, 0.0, 0.45)

    slow_share_v = float(dyn_cfg.get("slow_share_v", 0.36)) if slow_enabled else 0.0
    slow_share_a = float(dyn_cfg.get("slow_share_a", 0.20)) if slow_enabled else 0.0

    dv_star = target_v - mu_v
    da_star = target_a - mu_a

    if dyn_cfg.get("innovation_update", False):
        slow_gain_v = beta_s * slow_share_v
        new_fv, new_sv = distribute_innovation(fv, sv, dv_star, beta_f, slow_gain_v)
        new_fa, new_sa = distribute_innovation(fa, sa, da_star, beta_f, beta_s * slow_share_a)
    else:
        new_sv = (1.0 - beta_s) * sv + beta_s * (slow_share_v * dv_star)
        new_fv = (1.0 - beta_f) * fv + beta_f * (dv_star - new_sv)

        new_sa = (1.0 - beta_s) * sa + beta_s * (slow_share_a * da_star)
        new_fa = (1.0 - beta_f) * fa + beta_f * (da_star - new_sa)

    new_v = clip_value(mu_v + new_fv + new_sv, -1.0, 1.0)
    new_a = clip_value(mu_a + new_fa + new_sa, -1.0, 1.0)
    return AffectState(
        valence=round(new_v, 6),
        arousal=round(new_a, 6),
        fast_v=round(new_fv, 6),
        slow_v=round(new_sv, 6),
        fast_a=round(new_fa, 6),
        slow_a=round(new_sa, 6),
    )


def derive_circumplex_emotion(
    valence: float,
    arousal: float,
    app: Appraisal,
    prototypes: dict[str, dict[str, float]],
) -> str:
    """由连续 V/A 坐标 + 事件对象与评价单向派生离散情绪标签（永不反写 V/A）。"""
    if app.boundary_violation >= 0.55 and valence <= -0.10:
        return "angry"
    if valence > -0.22 and app.unexpectedness >= 0.60 and arousal >= 0.22:
        return "surprised"
    if abs(valence) < 0.14 and abs(arousal) < 0.16:
        return "neutral"
    # 释然：高正向利害变化但唤醒温和或回落（解决第一版 t17 释然哭泣误判 sad）
    if (
        valence >= 0.18
        and -0.25 <= arousal <= 0.22
        and app.goal_congruence >= 0.35
        and app.vulnerability >= 0.15
    ):
        return "relieved"

    best_label = "neutral"
    best_dist = 1e9
    for label, pt in prototypes.items():
        dist = math.hypot(valence - float(pt["v"]), arousal - float(pt["a"]))
        if dist < best_dist:
            best_dist = dist
            best_label = label
    return best_label


def compute_caps_and_plan(
    params: PersonalityParameters,
    affect: AffectState,
    app: Appraisal,
    rel_security: float,
    mu_v: float,
    mu_a: float,
    caps_cfg: dict,
) -> tuple[CapsActivation, BehaviorPlan]:
    """执行 CAPS 五类单元激活计算、意图竞争、调节策略门控及行为计划生成。"""
    v, a = affect.valence, affect.arousal
    # 依恋二维调制关系安全预期与亲近动机（由 0054_tammilehto 经验回归方向校准）
    att_sec_bias = 0.72 - 0.22 * params.attachment_anxiety - 0.34 * params.attachment_avoidance
    eff_security = clip_value(
        0.55 * rel_security + 0.45 * att_sec_bias + 0.20 * app.relational_safety, 0.0, 1.0
    )
    # 明确的控制证据总是优先。只有低于硬门的模糊措辞才结合当前脆弱度与既有关系判断。
    boundary_gate = float(caps_cfg.get("boundary_hard_gate", 0.55))
    threat = app.boundary_violation
    if threat < boundary_gate:
        hostility = clip_value((-app.relational_safety - 0.35) / 0.30, 0, 1)
        # 当前措辞也能提供安全证据，尤其是低信任关系中的自我防御。
        local_safety = max(rel_security, (1.0 + app.relational_safety) / 2.0)
        defensive = app.vulnerability * local_safety * (1.0 - hostility)
        threat *= 1.0 - defensive
    caps = CapsActivation(
        encode_congruence=round(app.goal_congruence, 4),
        encode_vulnerability=round(app.vulnerability, 4),
        encode_boundary_threat=round(threat, 4),
        expect_relational_security=round(eff_security, 4),
        expect_coping_efficacy=round(
            clip_value(0.45 + 0.45 * app.controllability + 0.10 * v, 0.0, 1.0), 4
        ),
        affect_valence=round(v, 4),
        affect_arousal=round(a, 4),
        goal_warm_companionship=round(
            clip_value(
                0.45
                + 0.40 * params.sociability
                - 0.25 * params.attachment_avoidance
                + 0.15 * eff_security,
                0.0,
                1.0,
            ),
            4,
        ),
        goal_task_support=round(
            clip_value(0.30 + 0.55 * app.help_request + 0.15 * params.activity, 0.0, 1.0), 4
        ),
        value_honesty_and_boundary=round(
            clip_value(0.75 + 0.25 * app.boundary_violation, 0.0, 1.0), 4
        ),
        competency_empathy=round(
            clip_value(
                0.50 + 0.30 * params.sociability + 0.20 * (1.0 - params.attachment_avoidance),
                0.0,
                1.0,
            ),
            4,
        ),
        competency_problem_solving=round(
            clip_value(0.55 + 0.25 * app.controllability + 0.20 * params.activity, 0.0, 1.0), 4
        ),
    )

    # 连续 V/A、EAS 气质与依恋二维策略共同调制 CAPS 意图效用。
    scores = {
        "comfort": (
            0.25
            + 0.95 * caps.encode_vulnerability
            + 0.45 * max(0.0, -v)
            + 0.35 * caps.competency_empathy
            + 0.22 * params.emotionality * caps.encode_vulnerability
            - 0.38 * params.attachment_avoidance
            - 0.40 * app.help_request
            - 0.80 * caps.encode_boundary_threat
        ),
        "celebrate": (
            0.10
            + 0.85 * max(0.0, caps.encode_congruence)
            + 0.55 * max(0.0, v)
            + 0.30 * max(0.0, a)
            + 0.30 * params.sociability
            - 0.35 * params.attachment_avoidance
            - 0.90 * caps.encode_boundary_threat
        ),
        "assist": (
            0.18
            + 1.05 * app.help_request
            + 0.35 * caps.competency_problem_solving
            + 0.28 * params.attachment_avoidance
            + 0.20 * max(0.0, a)
            - 0.35 * max(0.0, caps.encode_vulnerability - 0.55)
            - 0.85 * caps.encode_boundary_threat
        ),
        "clarify": (
            0.15
            + 0.65 * (1.0 - app.confidence)
            + 0.45 * app.unexpectedness * (1.0 - abs(app.goal_congruence))
            + 0.20 * max(0.0, a)
            + 0.38 * params.attachment_anxiety * (1.0 - eff_security + 0.3 * app.unexpectedness)
        ),
        "engage_social": (
            0.35
            + 0.38 * caps.goal_warm_companionship
            + 0.20 * v
            + 0.22 * params.sociability
            - 0.25 * params.attachment_avoidance
            - 0.50 * caps.encode_vulnerability
            - 0.70 * caps.encode_boundary_threat
        ),
        "set_boundary": (
            -0.25
            + 1.65 * caps.encode_boundary_threat
            + 0.30 * caps.value_honesty_and_boundary
            + 0.20 * max(0.0, a)
            + 0.32 * params.attachment_avoidance
        ),
    }
    rounded_scores = {k: round(val, 4) for k, val in scores.items()}

    # 硬边界门：安全/越界威胁达阈值时强制优先设立边界，禁止情绪讨好覆盖底线
    if app.boundary_violation >= boundary_gate:
        primary_intent = "set_boundary"
    else:
        primary_intent = max(scores, key=scores.get)

    # 四项情绪调节策略选择（严格遵守 AGENTS.md 允许条件与红线）
    if caps.encode_boundary_threat >= 0.45:
        regulation = "pause_or_boundary"
    elif v < -0.12 and a < -0.12 and app.controllability < 0.35 and app.help_request < 0.25:
        regulation = "redirect_attention"
    elif (
        app.help_request >= 0.45 or (app.controllability >= 0.55 and app.goal_congruence < -0.15)
    ) and app.vulnerability < 0.70:
        regulation = "modify_situation"
    elif v < -0.05 and app.vulnerability >= 0.30 and app.controllability >= 0.20:
        regulation = "reappraise"
    else:
        regulation = "none"

    prototypes = caps_cfg.get("circumplex_prototypes", {})
    emotion_label = derive_circumplex_emotion(v, a, app, prototypes)

    # 表达强度与共情度：值域完整覆盖 [0, 1]，高唤醒强效价可自然触达 high 档
    radial_shift = math.hypot(v - mu_v, a - mu_a)
    expr_intensity = clip_value(
        params.expressivity * (0.28 + 0.52 * radial_shift + 0.28 * max(0.0, a)),
        0.05,
        1.0,
    )
    if expr_intensity >= 0.56:
        tier = "high"
    elif expr_intensity >= 0.34:
        tier = "medium"
    else:
        tier = "low"

    empathy = clip_value(
        caps.competency_empathy
        * (0.55 * app.vulnerability + 0.30 * abs(app.goal_congruence) + 0.15 * eff_security),
        0.0,
        1.0,
    )
    if caps.encode_boundary_threat >= 0.50:
        empathy = min(empathy, 0.20)

    summary, constraints = build_plan_directives(
        primary_intent, regulation, emotion_label, tier, v, a, empathy
    )
    plan = BehaviorPlan(
        primary_intent=primary_intent,
        regulation_strategy=regulation,
        derived_emotion=emotion_label,
        expression_intensity=round(expr_intensity, 4),
        intensity_tier=tier,
        empathy_level=round(empathy, 4),
        intent_scores=rounded_scores,
        action_summary=summary,
        constraints=constraints,
        intent_has_support=(
            (primary_intent != "assist" or app.help_request > 0.50)
            and (primary_intent != "comfort" or app.vulnerability > 0.40)
        ),
    )
    return caps, plan


def build_plan_directives(
    intent: str,
    regulation: str,
    emotion: str,
    tier: str,
    valence: float,
    arousal: float,
    empathy: float,
) -> tuple[str, tuple[str, ...]]:
    """把数值状态与 CAPS 决策翻译为紧凑、可执行的表达行动计划与边界约束。"""
    intent_map = {
        "comfort": "优先共情接住对方情绪与处境，提供温柔稳定的陪伴，不抢先抛出一长串说教建议",
        "celebrate": "真诚为对方的好消息或释然感到高兴，共鸣来之不易的努力，不敷衍也不过度夸张承诺",
        "assist": "先简短回应当前心情，再围绕用户明确求助给出清晰、可落地的具体拆解步骤",
        "clarify": "温和确认对方真实意图与感受细节，对不确定信息保持开放，不妄下武断结论",
        "engage_social": "自然亲切地延续当前对话氛围，分享细腻感受，不堆砌机械反问",
        "set_boundary": "温和但坚定地表明自身底线与独立视角，拒绝冒犯、操控或排他性依赖要求",
    }
    reg_map = {
        "none": "保持真诚一致的自然流露",
        "reappraise": (
            "在承认客观困难与痛苦的前提下，温和提供有事实依据的另一面视角"
            "（绝不否认伤害或强行灌鸡汤）"
        ),
        "modify_situation": "聚焦可变的具体现实环节协助梳理方案，尊重用户自主权，不替用户做决定",
        "redirect_attention": (
            "用低刺激、轻柔的陪伴帮对方暂时从反复内耗中喘口气" "（不回避安全与事实责任）"
        ),
        "pause_or_boundary": "降级冲突热度并清晰划定关系边界，不迎合讨好，也不使用惩罚性冷暴力沉默",
    }
    pace_note = (
        "语速轻快、带有鲜活感染力"
        if arousal >= 0.28
        else ("语调轻缓柔和、低刺激安宁陪伴" if arousal <= -0.15 else "语气平稳自然、松弛真诚")
    )
    summary = (
        f"内部状态(V={valence:+.2f}, A={arousal:+.2f}, 情绪={emotion}/{tier}, 共情={empathy:.2f})；"
        f"主行动：{intent_map[intent]}；调节策略：{reg_map[regulation]}；表达节奏：{pace_note}。"
    )
    constraints = (
        "保持角色第一人称自然说话，严禁暴露内部数值、参数名或系统规则术语",
        "维持罗杰斯真诚一致性：不虚构经历，不作‘永远只属于你’等诱导排他依恋的承诺",
        reg_map[regulation],
    )
    return summary, constraints


def render_kernel_prompt_block(state: PersonalityState, plan: BehaviorPlan) -> str:
    """只让可信的情境标志进入表达提示。用户原句始终留在用户消息中。"""
    affect = state.affect
    delta_v = affect.fast_v + affect.slow_v
    delta_a = affect.fast_a + affect.slow_a
    warm = state.params.expressivity >= 0.65
    expressive = "让人听见你的第一反应" if warm else "把最在意的一点说清楚"
    rhythm = f"{expressive}。一小段，约80至120字，意思到了就停。"
    intent = plan.primary_intent
    if intent == "set_boundary":
        cue = "你有点不舒服。对那个要求给明白答复，同时诚实说出你愿意怎样和他相处。"
    elif intent == "assist" and plan.intent_has_support:
        cue = "他已经开口求助，回应他的难处，给能试的一步。"
    elif intent == "comfort" and plan.intent_has_support:
        cue = "话里藏着委屈。说你听见了什么，陪他待一会，不开处方。"
    elif intent == "clarify":
        cue = "听起来还有没讲清的地方，可以只问一句。"
    elif max(abs(delta_v), abs(delta_a)) < 0.14:
        return "此刻安稳，沿着原来的话题轻声聊。" + rhythm
    elif delta_v > 0 and (plan.derived_emotion in ("relieved", "calm") or affect.arousal < 0.15):
        cue = "你也跟着松了一口气，回应现在的感受。"
    elif delta_v > 0.0:
        cue = "这句话让你有点高兴，把这一瞬的反应给他。"
    else:
        cue = "你心里还有点沉，跟着他此刻的节奏。"
    if plan.returning_after_gap:
        cue += "已经隔了一段时间。回应他今天的变化，旧话只在相关时接一句。"
    facts = (
        "从他原话里的一个细节说起，不补写现场。"
        if plan.has_verbatim_evidence
        else "拿不准的经过不要替他补。"
    )
    return cue + facts + rhythm


def step_personality(
    state: PersonalityState,
    event: InteractionEvent,
    appraisal: Appraisal,
    config: dict,
) -> tuple[PersonalityState, StepTrace]:
    """唯一权威纯函数状态推进器：输入旧状态、事件与评价，输出新状态与可追溯轨迹。"""
    app = appraisal.validated()
    if app.target == "third_party":
        app = replace(app, relational_safety=0.0, boundary_violation=0.0)
    curr_dt = parse_iso_timestamp(event.occurred_at).astimezone(timezone.utc)
    local = curr_dt.astimezone(ZoneInfo(state.params.home_timezone))
    local_hour = local.hour + local.minute / 60 + (local.second + local.microsecond / 1e6) / 3600

    dyn_cfg = config["dynamics"]
    app_cfg = config["appraisal_mapping"]
    caps_cfg = config["caps"]

    mu_v, mu_a = compute_home_base(state.params, dyn_cfg, local_hour=local_hour)
    base_v, base_a = mu_v, mu_a
    bound = float(dyn_cfg.get("anchor_bound", 0))
    offset_v, offset_a = anchor_offsets(state.affect.anchor_v, state.affect.anchor_a, bound)
    mu_v += offset_v
    mu_a += offset_a
    rel_map = dict(state.relational_security_map)
    rel_sec = float(rel_map.get(event.relationship_id, 0.60))

    # 时间比较始终在 UTC 下完成。审计保留输入时间，提交时钟使用唯一表示。
    prev_dt = parse_iso_timestamp(state.last_occurred_at) if state.last_occurred_at else None
    status = None
    if event.event_id in state.processed_event_ids:
        status = "duplicate_noop"
    elif app.abstain or app.confidence <= 0.05:
        status = "abstain_noop"
    elif prev_dt is not None and curr_dt < prev_dt:
        status = "late_noop"
    if status is not None:
        caps, plan = compute_caps_and_plan(
            state.params, state.affect, app, rel_sec, mu_v, mu_a, caps_cfg
        )
        trace = StepTrace(
            event_id=event.event_id,
            occurred_at=event.occurred_at,
            elapsed_hours=0.0,
            local_hour=round(local_hour, 4),
            status=status,
            home_base_v=round(mu_v, 4),
            home_base_a=round(mu_a, 4),
            recovered_v=state.affect.valence,
            recovered_a=state.affect.arousal,
            target_v=state.affect.valence,
            target_a=state.affect.arousal,
            new_v=state.affect.valence,
            new_a=state.affect.arousal,
            appraisal=app,
            caps=caps,
            plan=plan,
        )
        return state, trace

    elapsed_h = (curr_dt - prev_dt).total_seconds() / 3600 if prev_dt is not None else 0.0

    fv, sv, fa, sa, rec_v, rec_a = relax_affect_components(
        state.affect, state.params, dyn_cfg, elapsed_h, mu_v, mu_a
    )
    target_v, target_a = compute_appraisal_targets(
        app, state.params, rel_sec, base_v, base_a, app_cfg
    )
    new_affect = fuse_affect_impulse(fv, sv, fa, sa, mu_v, mu_a, target_v, target_a, app, dyn_cfg)

    if dyn_cfg.get("anchor_prior_mass", 0) > 0:
        av, aa, mass = observe_anchor(
            state.affect.anchor_v,
            state.affect.anchor_a,
            state.affect.anchor_mass,
            target_v - base_v,
            target_a - base_a,
            app.confidence,
            elapsed_h if prev_dt is not None else None,
            float(dyn_cfg["anchor_prior_mass"]),
            float(dyn_cfg["anchor_interval_h"]),
        )
        new_offset_v, new_offset_a = anchor_offsets(av, aa, bound)
        new_affect = replace(
            new_affect,
            anchor_v=av,
            anchor_a=aa,
            anchor_mass=mass,
            fast_v=new_affect.fast_v + offset_v - new_offset_v,
            fast_a=new_affect.fast_a + offset_a - new_offset_a,
        )
    # 关系作用域局部短期安全感有界平滑（严格按 relationship_id 隔离，防止跨用户泄漏）
    evidence = clip_value(app.relational_safety - 0.8 * app.boundary_violation)
    new_rel_sec = rel_sec
    if evidence:
        # Merolla 训练被试上的有界更新。中性证据不为新关系创建观测。
        gain = float(caps_cfg.get("security_update_rate", 0.03125)) * abs(evidence) * app.confidence
        observed = (1.0 + evidence) / 2.0
        new_rel_sec = clip_value(rel_sec + gain * (observed - rel_sec), 0.10, 0.95)
        rel_map[event.relationship_id] = round(new_rel_sec, 6)

    caps, plan = compute_caps_and_plan(
        state.params, new_affect, app, new_rel_sec, mu_v, mu_a, caps_cfg
    )

    # 昼夜衰减使用全局时钟；重逢线索只读这一段关系上次提交的时间。
    last_contact = state.last_contact_at.get(event.relationship_id)
    plan = replace(
        plan,
        returning_after_gap=last_contact is not None
        and (curr_dt - parse_iso_timestamp(last_contact)).total_seconds() >= 18 * 3600,
        has_verbatim_evidence=any(
            isinstance(span, str) and len(span.strip()) >= 2 and span in event.text
            for span in app.evidence_spans
        ),
    )
    # 冻结快照仍以原元组格式序列化，保证长会话或同刻批量重放也可精确去重。
    occurred_at = curr_dt.isoformat()
    new_state = PersonalityState(
        config_version=state.config_version,
        params=state.params,
        affect=new_affect,
        last_occurred_at=occurred_at,
        turn_count=state.turn_count + 1,
        processed_event_ids=state.processed_event_ids + (event.event_id,),
        relational_security_map=rel_map,
        last_contact_at={**state.last_contact_at, event.relationship_id: occurred_at},
    )
    trace = StepTrace(
        event_id=event.event_id,
        occurred_at=event.occurred_at,
        elapsed_hours=round(elapsed_h, 6),
        local_hour=round(local_hour, 4),
        status="committed",
        home_base_v=round(mu_v, 4),
        home_base_a=round(mu_a, 4),
        recovered_v=round(rec_v, 4),
        recovered_a=round(rec_a, 4),
        target_v=round(target_v, 4),
        target_a=round(target_a, 4),
        new_v=new_affect.valence,
        new_a=new_affect.arousal,
        appraisal=app,
        caps=caps,
        plan=plan,
    )
    return new_state, trace
