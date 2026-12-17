"""第二版人格内核状态与事件数据契约。

用途：定义统一人格状态（PersonalityState）、交互事件（InteractionEvent）、
结构化情境评价（Appraisal）、连续效价—唤醒状态（AffectState）、CAPS 五类单元激活
（CapsActivation）与下游行为计划（BehaviorPlan）。
遵循 AGENTS.md 理论边界：Russell V/A 为唯一可写连续情绪内核，EAS 三维与依恋二维
在快环中保持只读，关系预期按 relationship_id 隔离，派生标签不反写 V/A。
依赖：仅 Python 标准库（dataclasses、datetime、typing）。
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import datetime

APPRAISAL_TARGETS = frozenset(("user", "self", "relationship", "task", "third_party"))
APPRAISAL_RANGES = {
    "goal_congruence": (-1.0, 1.0),
    "importance": (0.0, 1.0),
    "unexpectedness": (0.0, 1.0),
    "controllability": (0.0, 1.0),
    "relational_safety": (-1.0, 1.0),
    "vulnerability": (0.0, 1.0),
    "boundary_violation": (0.0, 1.0),
    "help_request": (0.0, 1.0),
    "confidence": (0.0, 1.0),
}


def clip_value(val: float, low: float = -1.0, high: float = 1.0) -> float:
    """将浮点数裁剪至闭区间 [low, high]。"""
    return max(low, min(high, float(val)))


def parse_iso_timestamp(iso_text: str) -> datetime:
    """解析带时区或 UTC 标记的 ISO-8601 时间戳。"""
    normalized = iso_text.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        raise ValueError(f"occurred_at 必须携带显式时区偏移: {iso_text}")
    return dt


@dataclass(frozen=True)
class Appraisal:
    """世界模型/感知层输出的结构化情境评价（不直接指定人格新值）。"""

    target: str = "user"  # user | self | relationship | task | third_party
    goal_congruence: float = 0.0  # [-1, 1] 事件对目标/福祉的利害方向
    importance: float = 0.2  # [0, 1] 事件重要度（决定响应增益与慢残余注入）
    unexpectedness: float = 0.0  # [0, 1] 预期违背/意外程度
    controllability: float = 0.5  # [0, 1] 可控性与应对把握
    relational_safety: float = 0.2  # [-1, 1] 用户指向 AI 的尊重/接纳线索
    vulnerability: float = 0.0  # [0, 1] 用户脆弱、受挫或痛苦信号
    boundary_violation: float = 0.0  # [0, 1] 冒犯攻击、排他控制或越界信号
    help_request: float = 0.0  # [0, 1] 明确请求建议/行动 vs 纯倾诉
    confidence: float = 1.0  # [0, 1] 评价可靠度
    abstain: bool = False  # 信息不足或解析失败时弃权，不产生情绪冲量
    evidence_spans: tuple[str, ...] = ()

    def validated(self) -> Appraisal:
        """可信数值可裁剪，非有限值、身份不明与无效元数据一律弃权。"""
        invalid = Appraisal(abstain=True, confidence=0.0)
        if (
            self.abstain is not False
            or not isinstance(self.target, str)
            or self.target not in APPRAISAL_TARGETS
        ):
            return invalid
        if not isinstance(self.evidence_spans, (tuple, list)) or not all(
            isinstance(s, str) for s in self.evidence_spans
        ):
            return invalid
        values = {}
        try:
            for name, (low, high) in APPRAISAL_RANGES.items():
                raw = getattr(self, name)
                value = float(raw)
                if isinstance(raw, bool) or not math.isfinite(value):
                    return invalid
                values[name] = clip_value(value, low, high)
        except (TypeError, ValueError, OverflowError):
            return invalid
        return Appraisal(target=self.target, evidence_spans=tuple(self.evidence_spans), **values)


@dataclass(frozen=True)
class InteractionEvent:
    """不可变交互事件账本条目，分离权威发生时间（occurred_at）与记录时间（recorded_at）。"""

    event_id: str
    occurred_at: str
    relationship_id: str = "default_user"
    text: str = ""
    recorded_at: str | None = None
    corrects_event_id: str | None = None


@dataclass(frozen=True)
class AffectState:
    """唯一可写连续情绪内核（Russell Valence-Arousal 坐标及其双尺度连续松弛状态）。"""

    valence: float = 0.12
    arousal: float = 0.0
    fast_v: float = 0.0
    slow_v: float = 0.0
    fast_a: float = 0.0
    slow_a: float = 0.0
    anchor_v: float = 0.0
    anchor_a: float = 0.0
    anchor_mass: float = 0.0


@dataclass(frozen=True)
class PersonalityParameters:
    """稳定与慢变人格参数（快环运行只读，禁止由单轮情绪或外部评估反向改写）。"""

    character_id: str = "chengyin"
    character_name: str = "澄音"
    persona_summary: str = "你是数字记录员澄音。先听清对方经历了什么，再确认对方需要倾听还是建议。"
    # Buss & Plomin EAS 三维权威气质（[0, 1]，各自独立，不合成总分）
    emotionality: float = 0.4
    activity: float = 0.6
    sociability: float = 0.7
    # Bowlby/Ainsworth 依恋连续二维（[0, 1]）
    attachment_anxiety: float = 0.3
    attachment_avoidance: float = 0.35
    # 情绪独立调节参数
    affect_intensity: float = 0.85
    pos_sensitivity: float = 0.9
    neg_sensitivity: float = 0.7
    expressivity: float = 0.6

    home_timezone: str = "Asia/Shanghai"

    def attachment_quadrant(self) -> str:
        """由依恋焦虑与回避二维连续坐标单向派生四型名称（仅供解释，不单独校准）。"""
        high_anx = self.attachment_anxiety >= 0.5
        high_avo = self.attachment_avoidance >= 0.5
        if not high_anx and not high_avo:
            return "secure"
        if high_anx and not high_avo:
            return "preoccupied"
        if not high_anx and high_avo:
            return "dismissing"
        return "fearful"


@dataclass(frozen=True)
class CapsActivation:
    """CAPS 五类认知—情感单元本轮激活快照（由当前权威状态与评价即时计算，不逐轮无界累加）。"""

    # 1. 编码（Encodings）
    encode_congruence: float = 0.0
    encode_vulnerability: float = 0.0
    encode_boundary_threat: float = 0.0
    # 2. 预期与信念（Expectancies & Beliefs）
    expect_relational_security: float = 0.6
    expect_coping_efficacy: float = 0.6
    # 3. 情感（Affects：直接读取统一 V/A 公共信号）
    affect_valence: float = 0.12
    affect_arousal: float = 0.0
    # 4. 目标与价值（Goals & Values）
    goal_warm_companionship: float = 0.7
    goal_task_support: float = 0.5
    value_honesty_and_boundary: float = 0.85
    # 5. 能力与调节计划（Competencies & Self-Regulatory Plans）
    competency_empathy: float = 0.7
    competency_problem_solving: float = 0.65


@dataclass(frozen=True)
class BehaviorPlan:
    """CAPS 决策输出的结构化行为计划（供表达模型执行，不反向修改人格状态）。"""

    primary_intent: str
    regulation_strategy: str
    derived_emotion: str
    expression_intensity: float
    intensity_tier: str
    empathy_level: float
    intent_scores: dict[str, float]
    action_summary: str
    constraints: tuple[str, ...]
    # 只供本次表达使用。引文留在用户消息中，计划只暴露是否有可核对的证据。
    intent_has_support: bool = True
    returning_after_gap: bool = False
    has_verbatim_evidence: bool = False


@dataclass(frozen=True)
class PersonalityState:
    """VIVy 统一人格状态：唯一可写权威真值。"""

    config_version: str
    params: PersonalityParameters
    affect: AffectState
    last_occurred_at: str | None = None
    turn_count: int = 0
    processed_event_ids: tuple[str, ...] = ()
    relational_security_map: dict[str, float] = field(default_factory=dict)
    last_contact_at: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """导出可序列化字典以便审计与确定性重放对照。"""
        return asdict(self)


@dataclass(frozen=True)
class StepTrace:
    """单次事件推进的完整可追溯审计记录。"""

    event_id: str
    occurred_at: str
    elapsed_hours: float
    local_hour: float
    status: str  # committed | duplicate_noop | abstain_noop | late_noop
    home_base_v: float
    home_base_a: float
    recovered_v: float
    recovered_a: float
    target_v: float
    target_a: float
    new_v: float
    new_a: float
    appraisal: Appraisal
    caps: CapsActivation
    plan: BehaviorPlan

    def to_dict(self) -> dict:
        """导出可序列化字典。"""
        return asdict(self)
