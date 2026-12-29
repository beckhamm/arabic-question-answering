"""A compact Transformer reader for extractive QA, trained from scratch (no pretrained weights).

Input: [CLS] question [SEP] context [SEP] -> start / end logits over tokens.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass
class ReaderConfig:
    vocab_size: int = 16000
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 1024
    max_len: int = 384
    dropout: float = 0.1
    pad_id: int = 0


class TinyReader(nn.Module):
    def __init__(self, cfg: ReaderConfig):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        self.pos = nn.Embedding(cfg.max_len, cfg.d_model)
        self.seg = nn.Embedding(2, cfg.d_model)
        self.norm = nn.LayerNorm(cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        layer = nn.TransformerEncoderLayer(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
        self.final = nn.LayerNorm(cfg.d_model)
        self.qa = nn.Linear(cfg.d_model, 2)
        self.mlm = nn.Linear(cfg.d_model, cfg.vocab_size)  # used only for masked-LM pretraining
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def encode(self, ids: torch.Tensor, segments: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(ids.size(1), device=ids.device).unsqueeze(0)
        h = self.drop(self.norm(self.tok(ids) + self.pos(pos) + self.seg(segments)))
        return self.final(self.encoder(h, src_key_padding_mask=ids.eq(self.cfg.pad_id)))

    def forward(self, ids, segments):
        start, end = self.qa(self.encode(ids, segments)).unbind(-1)
        return start, end

    def mlm_logits(self, ids, segments):
        return self.mlm(self.encode(ids, segments))

    def config_dict(self) -> dict:
        return asdict(self.cfg)
