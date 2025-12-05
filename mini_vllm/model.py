from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .kv_cache import KVCacheManager
from . import config


class TinyAttentionBlock(nn.Module):
    def __init__(self):
        super().__init__()
        hidden = config.HIDDEN_SIZE
        self.qkv = nn.Linear(hidden, hidden * 3, bias=False)
        self.proj = nn.Linear(hidden, hidden, bias=False)
        self.ff = nn.Sequential(
            nn.Linear(hidden, hidden * 4),
            nn.GELU(),
            nn.Linear(hidden * 4, hidden),
        )
        self.ln1 = nn.LayerNorm(hidden)
        self.ln2 = nn.LayerNorm(hidden)
        self.num_heads = config.NUM_HEADS
        self.head_dim = config.HEAD_DIM

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        b, t, h = x.shape
        x = x.view(b, t, self.num_heads, self.head_dim)
        return x

    def forward(
        self,
        x: torch.Tensor,
        past_k: torch.Tensor,
        past_v: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        x: [1, 1, hidden]; past_k/v: [T, heads, dim]
        """
        x_norm = self.ln1(x)
        qkv = self.qkv(x_norm)
        q, k, v = torch.chunk(qkv, 3, dim=-1)
        q = self._split_heads(q)  # [1,1,h,d]
        k = self._split_heads(k)
        v = self._split_heads(v)

        # 组合历史 KV
        if past_k.numel() > 0:
            k_cat = torch.cat([past_k.unsqueeze(0), k], dim=1)  # [1, T+1, h, d]
            v_cat = torch.cat([past_v.unsqueeze(0), v], dim=1)
        else:
            k_cat = k
            v_cat = v

        attn_scores = torch.einsum("bthd,bThd->bhtT", q, k_cat) / (self.head_dim**0.5)
        causal_mask = torch.triu(
            torch.ones_like(attn_scores), diagonal=1
        ) * -1e4  # 只对单 token，主要保证形状
        attn_scores = attn_scores + causal_mask
        attn = F.softmax(attn_scores, dim=-1)
        ctx = torch.einsum("bhtT,bThd->bthd", attn, v_cat)
        ctx = ctx.contiguous().view(x.shape[0], x.shape[1], -1)
        attn_out = self.proj(ctx)

        y = x + attn_out
        y = y + self.ff(self.ln2(y))
        return y, k.squeeze(0), v.squeeze(0)


class TinyTransformerLM(nn.Module):
    """
    极简单层 Transformer 语言模型，演示 KV Cache 使用。
    """

    def __init__(self, device: str = config.DEVICE):
        super().__init__()
        self.device = device
        self.embed = nn.Embedding(config.VOCAB_SIZE, config.HIDDEN_SIZE)
        self.block = TinyAttentionBlock()
        self.ln_f = nn.LayerNorm(config.HIDDEN_SIZE)
        self.head = nn.Linear(config.HIDDEN_SIZE, config.VOCAB_SIZE, bias=False)
        self.to(self.device)

    @torch.inference_mode()
    def generate_token(
        self,
        token_id: int,
        req_id: str,
        cache: KVCacheManager,
    ) -> int:
        """
        单 token 前向，使用并更新 KV cache。
        
        注意：这是一个随机初始化的演示模型，输出是随机的。
        要获得有意义的输出，需要加载预训练的模型权重。
        """
        x = self.embed(
            torch.tensor([[token_id]], device=self.device, dtype=torch.long)
        )  # [1,1,hidden]

        past_k, past_v = cache.get_kv(req_id, layer=0)
        hidden, new_k, new_v = self.block(x, past_k, past_v)
        cache.append(req_id, layer=0, k=new_k, v=new_v)

        logits = self.head(self.ln_f(hidden))[:, -1, :]  # [1, vocab]
        next_token = int(torch.argmax(logits, dim=-1).item())
        return next_token

