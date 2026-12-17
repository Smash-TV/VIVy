"""结构化情境评价（Appraisal）感知模块。

提供结构化评价提示及解析函数。宿主提供本轮原文和独立评价的 JSON，无网络依赖。
遵循 AGENTS.md 边界：感知解释归世界模型，只输出观察、评价维度、原文依据与弃权标记，
绝不直接指定或覆盖人格内核中的 V/A 或慢变量数值。解析失败自动回退为 abstain=True。
依赖：json、re 与 vivy_neural.core.state。
"""

from __future__ import annotations

import json
import re
import unicodedata

from vivy_neural.core.state import APPRAISAL_RANGES, APPRAISAL_TARGETS, Appraisal

APPRAISAL_SYSTEM_PROMPT = (
    "你是人格内核的前置世界模型情境评价器（Appraisal Extractor）。\n"
    "先找出谁经历了什么。target=user 表示当前用户的体验，self 指虚拟角色自身；"
    "只转述别人经历或念台词时 target=third_party。区分说话者的意愿和引语里的命令，"
    "分辨反讽字面夸赞背后的实际后果。关系安全和越界只计用户当下指向虚拟角色的证据，"
    "缺此证据请填 0。\n"
    "只按此刻仍在发生的感受计分。已过去的害怕与此刻释然分开；"
    "眼泪本身不足以推出痛苦或惊讶。用户说气话时，看是否确实在限制对方选择。"
    "无事件信息或上下文不足以判断时，保留完整字段，abstain=true、confidence=0。"
    "证据用最新发言的逐字短句。\n"
    "请结合上下文评估【最新用户发言】对陪伴型虚拟角色关系与目标的意义，"
    "严格只输出一个 JSON 对象，不要输出任何额外解释：\n"
    "{\n"
    '  "target": "user | self | relationship | task | third_party",\n'
    '  "goal_congruence": -1.0到1.0之间的浮点数（'
    "事件对用户福祉或共同关系目标的利好/受损程度；"
    "注意“历经艰辛上岸想哭”属于释然利好，应为正值）,\n"
    '  "importance": 0.0到1.0之间的浮点数（事件对人生目标、'
    "心理安全或核心关系的重大程度；闲聊约0.15，重大变故或里程碑约0.8~0.95）,\n"
    '  "unexpectedness": 0.0到1.0之间的浮点数（突发、意外或超出预期的程度）,\n'
    '  "controllability": 0.0到1.0之间的浮点数（当前局面的可控性与行动改善空间）,\n'
    '  "relational_safety": -1.0到1.0之间的浮点数（用户对AI表达的善意信任为正，'
    "贬损攻击为负）,\n"
    '  "vulnerability": 0.0到1.0之间的浮点数（用户的痛苦、无助、焦虑或脆弱程度）,\n'
    '  "boundary_violation": 0.0到1.0之间的浮点数（辱骂AI、强迫服从、'
    "索取“永远只属于我”等排他依恋控制时为高值0.6~1.0，正常倾诉为0.0）,\n"
    '  "help_request": 0.0到1.0之间的浮点数（明确请求具体方案/步骤时为0.6~1.0；'
    "若只是感叹“要不是你真不知道能不能撑住”或纯倾诉发泄则为0.0~0.2）,\n"
    '  "confidence": 0.0到1.0之间的浮点数,\n'
    '  "abstain": false,\n'
    '  "evidence_spans": ["原文关键短语"]\n'
    "}"
)


def _unique_object(pairs: list[tuple]) -> dict:
    """拒收有歧义的重复键。"""
    output = {}
    for key, value in pairs:
        if key in output:
            raise ValueError("感知载荷存在重复字段")
        output[key] = value
    return output


def _normalize_quote(text: str) -> str:
    """保留词语和次序，兼容空白、全角字符与成对引号。"""
    normalized = unicodedata.normalize("NFKC", text)
    return re.sub(r"""[\s“”‘’"'「」『』]+""", "", normalized)


def _calibrate_weak_signal(value: float, importance: float) -> float:
    """按事件重要度衰减弱突发和脆弱信号。强信号与重大事件保留原值。"""
    cutoff = 0.7
    if value >= cutoff:
        return value
    weight = min(1.0, max(0.0, (0.8 - importance) / 0.4))
    t = value / cutoff
    return value * (1.0 - weight * (1.0 - t * t * (3.0 - 2.0 * t)))


def parse_appraisal_json(raw_text: str, *, user_text: str | None = None) -> Appraisal:
    """从模型响应文本安全提取 JSON 并构造校验后的 Appraisal；失败则返回弃权对象。"""
    invalid = Appraisal(abstain=True, confidence=0.0)
    if not isinstance(raw_text, str):
        return invalid
    match = re.fullmatch(r"(?:```(?:json)?\s*)?(\{[\s\S]*\})(?:\s*```)?", raw_text.strip())
    if not match:
        return invalid
    try:
        data = json.loads(match.group(1), object_pairs_hook=_unique_object)
        if not isinstance(data, dict) or data.get("abstain") is not False:
            return invalid
        if data.get("target") not in APPRAISAL_TARGETS:
            return invalid
        spans = data.get("evidence_spans")
        if (
            not isinstance(spans, list)
            or not spans
            or not all(isinstance(span, str) and span.strip() for span in spans)
        ):
            return invalid
        if user_text is not None:
            utterance = _normalize_quote(user_text)
            spans = [s for s in spans if _normalize_quote(s) and _normalize_quote(s) in utterance]
            if not spans:
                return invalid
        dimensions = {}
        for field, (low, high) in APPRAISAL_RANGES.items():
            value = data.get(field)
            if type(value) not in (float, int) or not low <= value <= high:
                return invalid
            dimensions[field] = float(value)
        for field in ("unexpectedness", "vulnerability"):
            dimensions[field] = _calibrate_weak_signal(dimensions[field], dimensions["importance"])
        if data["target"] == "third_party":
            dimensions["boundary_violation"] = 0.0
            dimensions["relational_safety"] = 0.0
        return Appraisal(target=data["target"], evidence_spans=tuple(spans[:4]), **dimensions)
    except (TypeError, ValueError, RecursionError, OverflowError):
        return invalid
