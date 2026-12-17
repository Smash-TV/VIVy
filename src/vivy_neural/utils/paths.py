"""公开实验的配置、训练数据和模型路径，只依赖标准库。"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_V2_CONFIG = PROJECT_ROOT / "configs" / "personality_v2.json"
LEIYU_LABELED_DIR = PROJECT_ROOT / "data" / "labeled" / "leiyu"
MODELS_DIR = PROJECT_ROOT / "models"
LORA_MODELS_DIR = MODELS_DIR / "lora"
OTHER_MODELS_DIR = MODELS_DIR / "other"
PRETRAINED_MODELS_DIR = MODELS_DIR / "pretrained"


def build_model_artifact_paths(
    model_name: str,
    version: int,
    epoch: int,
    *,
    is_lora: bool,
    date_str: str,
    suffix: str = ".pt",
) -> tuple[Path, Path]:
    """按项目版本规范生成模型子文件夹路径与权重文件路径。

    示例：
      - LoRA 模型: models/lora/Biopunk_LoRA_v1_20261207/Biopunk_v1_500.pt
      - 其它模型:  models/other/Biopunk_v1_20261207/Biopunk_v1_500.pt
    """
    if not model_name or version < 1 or epoch < 0 or len(date_str) != 8 or not date_str.isdigit():
        raise ValueError("模型名称、版本号、训练轮数或 8 位日期格式非法")
    if is_lora:
        folder = LORA_MODELS_DIR / f"{model_name}_LoRA_v{version}_{date_str}"
    else:
        folder = OTHER_MODELS_DIR / f"{model_name}_v{version}_{date_str}"
    weight_file = folder / f"{model_name}_v{version}_{epoch}{suffix}"
    return folder, weight_file
