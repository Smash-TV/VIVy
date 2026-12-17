"""连续 V/A 的后验基线与事件创新分配，仅由运行器在有效提交时调用。"""

from __future__ import annotations

import math


def anchor_offsets(mean_v: float, mean_a: float, bound: float) -> tuple[float, float]:
    """保留未截断的后验统计量，只约束其对当前吸引子的位移。"""
    return max(-bound, min(bound, mean_v)), max(-bound, min(bound, mean_a))


def observe_anchor(
    mean_v: float,
    mean_a: float,
    mass: float,
    target_offset_v: float,
    target_offset_a: float,
    confidence: float,
    gap_hours: float | None,
    prior_mass: float,
    interval_hours: float,
) -> tuple[float, float, float]:
    """后验先验均值为零；短时间内的重复测量按实际间隔降低有效信息量。

    输入目标减去角色在该时刻的原始气质/昼夜基线；缺少历史的第一次观测计满权重。
    同时刻事件仍可触发快速反应，但不能重复累计长程基线证据。
    """
    if prior_mass <= 0:
        return mean_v, mean_a, mass
    freshness = 1.0
    if gap_hours is not None and interval_hours > 0:
        freshness = -math.expm1(-max(0.0, gap_hours) / interval_hours)
    weight = confidence * freshness
    gain = weight / (prior_mass + mass + weight)
    return (
        mean_v + gain * (target_offset_v - mean_v),
        mean_a + gain * (target_offset_a - mean_a),
        mass + weight,
    )


def distribute_innovation(
    fast: float,
    slow: float,
    target_offset: float,
    total_gain: float,
    slow_gain: float,
) -> tuple[float, float]:
    """将目标与恢复状态间的同一个预测误差分给快慢分量，保持总响应增益有界。"""
    innovation = target_offset - fast - slow
    slow_gain = min(total_gain, max(0.0, slow_gain))
    return fast + (total_gain - slow_gain) * innovation, slow + slow_gain * innovation
