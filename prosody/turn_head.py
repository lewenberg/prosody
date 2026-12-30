"""4-way causal DuplexTurnHead on top of Canary-Qwen-2.5B's FastConformer encoder.

Replaces the Whisper-small encoder so one single FastConformer encoder powers both:
  - 12.5 Hz turn-taking & echo-proof barge-in (LISTEN / SPEAK / YIELD / BACKCHANNEL)
  - High-accuracy ASR transcription on SPEAK
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

LISTEN = 0
SPEAK = 1
YIELD = 2
BACKCHANNEL = 3
TURN_LABELS = ("LISTEN", "SPEAK", "YIELD", "BACKCHANNEL")


@dataclass
class ConformerTurnConfig:
    encoder_dim: int = 1024  # nvidia/canary-qwen-2.5b FastConformer hidden size
    d_model: int = 384
    n_heads: int = 6
    n_layers: int = 4
    n_classes: int = 4
    dropout: float = 0.1


class CausalTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=attn_mask, is_causal=False, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class ConformerTurnHead(nn.Module):
    """Causal 12.5 Hz 4-way turn-taking head (~7M params).

    Inputs:
      - enc_states: [B, T, encoder_dim] from Canary-Qwen FastConformer (12.5 Hz = 80 ms/frame)
      - mic_rms:    [B, T, 1] user microphone RMS per 80 ms frame
      - spk_rms:    [B, T, 1] assistant speaker RMS per 80 ms frame (for echo rejection)
    Returns:
      - logits:     [B, T, 4] for (LISTEN, SPEAK, YIELD, BACKCHANNEL)
    """

    def __init__(self, cfg: ConformerTurnConfig | None = None):
        super().__init__()
        self.cfg = cfg or ConformerTurnConfig()
        self.in_proj = nn.Sequential(
            nn.Linear(self.cfg.encoder_dim + 2, self.cfg.d_model),
            nn.LayerNorm(self.cfg.d_model),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [CausalTransformerBlock(self.cfg.d_model, self.cfg.n_heads, self.cfg.dropout) for _ in range(self.cfg.n_layers)]
        )
        self.out_norm = nn.LayerNorm(self.cfg.d_model)
        self.head = nn.Linear(self.cfg.d_model, self.cfg.n_classes)

    def forward(
        self,
        enc_states: torch.Tensor,
        mic_rms: torch.Tensor,
        spk_rms: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat([enc_states, mic_rms, spk_rms], dim=-1)
        x = self.in_proj(x)
        t = x.shape[1]
        causal_mask = torch.triu(torch.full((t, t), float("-inf"), device=x.device, dtype=x.dtype), diagonal=1)
        for blk in self.blocks:
            x = blk(x, causal_mask)
        return self.head(self.out_norm(x))
