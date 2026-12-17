"""用合成台词验证输入隔离、原量纲目标、两种神经读出与权重重载。"""

import json

import pytest

torch = pytest.importorskip("torch", minversion="2.6")

from vivy_neural.core.state import APPRAISAL_RANGES  # noqa: E402
from vivy_neural.modules.leiyu_neural import (  # noqa: E402
    CLASS_LABELS,
    LeiyuNetwork,
    NeuralConfig,
    encode_inputs,
    encode_targets,
    load_split,
)


def make_row(index: int) -> dict:
    return {
        "utterance": f"我们明天再聊好吗？{index}",
        "acting_cue": "轻声",
        "scene_id": "room",
        "timeline_group": "day",
        "turn_index": index,
        "speaker_valence": -0.2,
        "speaker_arousal": 0.6,
        "appraisal": {key: (low + high) / 2 for key, (low, high) in APPRAISAL_RANGES.items()},
        "speaker_intent": "clarify",
        "speaker_emotion": "calm",
        "speaker_regulation": "none",
        "split": "train",
    }


def test_features_ignore_targets_and_future():
    config = NeuralConfig()
    first, second = make_row(1), make_row(2)
    ids = encode_inputs([first, second], config)
    assert ids[1, 2].count_nonzero() > 0
    assert torch.equal(ids[:1], encode_inputs([first], config))
    second.update(appraisal=None, speaker_intent="bad", speaker_valence=99, raw_speaker_arousal=123)
    assert torch.equal(ids, encode_inputs([first, second], config))
    no_history = encode_inputs([first, second], NeuralConfig(context=False, cues=False))
    assert no_history[:, 1:3].count_nonzero() == 0
    assert torch.equal(no_history[:, 0], ids[:, 0])


@pytest.mark.parametrize(
    "change",
    [{"scene_id": "outside"}, {"timeline_group": "next"}, {"turn_index": 4}, {"split": "val"}],
)
def test_history_isolated(change):
    first, second = make_row(1), make_row(2)
    second.update(change)
    assert not encode_inputs([first, second], NeuralConfig())[1, 2].any()


def test_training_loader_rejects_other_splits_before_opening(tmp_path):
    with pytest.raises(ValueError, match="train"):
        load_split(tmp_path, "test")
    (tmp_path / "train.jsonl").write_text(json.dumps({"split": "val"}), encoding="utf-8")
    with pytest.raises(ValueError, match="切分"):
        load_split(tmp_path, "train")


def test_pretrained_head_consumes_frozen_field_vectors():
    config = NeuralConfig(width=16, encoder="deberta")
    with pytest.raises(ValueError, match="冻结编码器"):
        encode_inputs([make_row(1)], config)
    with torch.inference_mode():
        output = LeiyuNetwork(config).eval()(torch.zeros(2, 4, 768))
    assert output["appraisal"].shape == (2, len(APPRAISAL_RANGES))
    assert torch.isfinite(output["va"]).all()


@pytest.mark.parametrize("encoder", ["mean", "attention"])
def test_neural_predictions_match_contract(encoder):
    rows = [make_row(1), make_row(2)]
    config = NeuralConfig(buckets=64, width=8, max_tokens=8, encoder=encoder)
    model = LeiyuNetwork(config).eval()
    ids = encode_inputs(rows, config)
    with torch.inference_mode():
        predicted = model(ids)
        clone = LeiyuNetwork(config).eval()
        clone.load_state_dict(model.state_dict())
        reloaded = clone(ids)
    targets = encode_targets(rows)
    assert set(targets) == set(predicted) == {"va", "appraisal", *CLASS_LABELS}
    assert predicted["va"].shape == targets["va"].shape == (2, 2)
    assert predicted["va"].abs().max() <= 1
    torch.testing.assert_close(targets["va"][0], torch.tensor([-0.2, 0.6]))
    for index, (low, high) in enumerate(APPRAISAL_RANGES.values()):
        assert torch.all(predicted["appraisal"][:, index] >= low)
        assert torch.all(predicted["appraisal"][:, index] <= high)
    for task, names in CLASS_LABELS.items():
        assert predicted[task].shape == (2, len(names))
        assert targets[task].tolist() == [names.index(row[f"speaker_{task}"]) for row in rows]
    for key, values in predicted.items():
        torch.testing.assert_close(values, reloaded[key])
