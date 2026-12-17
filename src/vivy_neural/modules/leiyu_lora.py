"""在离线 mDeBERTa 顶层学习低秩注意力更新，四类因果输入共用一次编码。"""

from __future__ import annotations

import math
from dataclasses import replace

import torch
from torch import nn

from vivy_neural.modules.leiyu_neural import LeiyuNetwork, NeuralConfig, input_fields
from vivy_neural.modules.leiyu_pretrained import _verified_snapshot


class LowRankProjection(nn.Module):
    """冻结原投影，在相同输入上叠加秩受限的增量。"""

    def __init__(self, original: nn.Linear, rank: int):
        super().__init__()
        self.original = original.requires_grad_(False)
        self.down = nn.Linear(original.in_features, rank, bias=False)
        self.up = nn.Linear(rank, original.out_features, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, inputs):
        return self.original(inputs) + self.up(self.down(inputs))


class AdaptedEncoder(nn.Module):
    """训练最后几层的 query/value 低秩矩阵和多任务头；权重与基础模型分开存放。"""

    def __init__(self, config: NeuralConfig):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer
        from transformers.utils import logging

        logging.disable_progress_bar()
        self.config = config
        snapshot = _verified_snapshot()
        self.tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        self.backbone = AutoModel.from_pretrained(
            snapshot,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            weights_only=True,
        ).requires_grad_(False)
        for layer in self.backbone.encoder.layer[-config.adapt_layers :]:
            attention = layer.attention.self
            for name in ("query_proj", "value_proj"):
                setattr(attention, name, LowRankProjection(getattr(attention, name), config.rank))
        self.head = LeiyuNetwork(
            replace(config, encoder="deberta"), self.backbone.config.hidden_size
        )

    def encode(self, rows):
        groups = list(input_fields(rows, self.config))
        texts = list(dict.fromkeys(text for group in groups for text in group if text))
        bank = (
            dict(
                zip(
                    texts,
                    self.tokenizer(
                        texts,
                        add_special_tokens=False,
                        truncation=True,
                        max_length=self.config.max_tokens,
                    )["input_ids"],
                )
            )
            if texts
            else {}
        )
        result = torch.zeros((len(rows), 2, self.config.max_tokens), dtype=torch.long)
        for i, group in enumerate(groups):
            ids, fields = [self.tokenizer.cls_token_id], [0]
            for field, text in enumerate(group, 1):
                pieces = bank.get(text, [])
                limit = (48, 23, self.config.max_tokens - 83, 7)[field - 1]
                pieces = pieces[:limit]
                if pieces:
                    ids.extend([*pieces, self.tokenizer.sep_token_id])
                    fields.extend([field] * len(pieces) + [0])
            result[i, 0, : len(ids)] = torch.tensor(ids)
            result[i, 1, : len(ids)] = torch.tensor(fields)
        return result.to(next(self.parameters()).device)

    def forward(self, batch):
        ids, fields = batch.unbind(1)
        if self.training and self.config.field_dropout:
            # 实际交互常常只有原话，按整轮移除舞台、历史与人物，不改写监督目标。
            text_only = torch.rand((len(ids), 1), device=ids.device) < self.config.field_dropout
            mask = text_only & ((fields > 1).int().cumsum(dim=1) > 0)
            ids = ids.masked_fill(mask, self.tokenizer.pad_token_id)
            fields = fields.masked_fill(mask, 0)
        valid = ids.ne(self.tokenizer.pad_token_id)
        hidden = self.backbone(input_ids=ids, attention_mask=valid).last_hidden_state
        pooled = []
        for field in range(1, 5):
            mask = fields.eq(field).unsqueeze(-1)
            pooled.append((hidden * mask).sum(1) / mask.sum(1).clamp_min(1))
        return self.head(torch.stack(pooled, dim=1))

    def adapter_state(self):
        return {name: p.detach() for name, p in self.named_parameters() if p.requires_grad}

    def load_adapter(self, weights):
        if weights.keys() != self.adapter_state().keys():
            raise ValueError("低秩参数名与骨干版本不匹配")
        self.load_state_dict(weights, strict=False)
