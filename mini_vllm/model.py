from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .kv_cache import KVCacheManager, NoCacheManager, SimpleKVCacheManager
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
        cache: KVCacheManager | SimpleKVCacheManager | NoCacheManager,
        token_history: list[int] | None = None,
    ) -> int:
        """
        单 token 前向，根据模式使用或更新 KV cache。
        
        注意：这是一个随机初始化的演示模型，输出是随机的。
        要获得有意义的输出，需要加载预训练的模型权重。
        """
        mode = config.ATTENTION_MODE
        
        if mode == "no_cache":
            # 非kv cache模式：重新计算所有历史token的attention
            if token_history is None:
                token_history = []
            all_tokens = token_history + [token_id]
            # 将所有token一起embed
            token_tensor = torch.tensor([all_tokens], device=self.device, dtype=torch.long)
            x = self.embed(token_tensor)  # [1, T, hidden]
            
            # 对每个token位置计算attention（需要重新计算所有K/V）
            # 这里我们使用一个简化的方法：对当前token计算attention，但需要所有历史token
            # 实际上应该对每个位置都计算，但为了效率，我们只对最后一个token计算
            # 但需要包含所有历史token的K/V
            
            # 计算所有token的K/V
            x_norm = self.block.ln1(x)  # [1, T, hidden]
            qkv = self.block.qkv(x_norm)  # [1, T, hidden*3]
            q, k, v = torch.chunk(qkv, 3, dim=-1)
            q = self.block._split_heads(q)  # [1, T, h, d]
            k = self.block._split_heads(k)  # [1, T, h, d]
            v = self.block._split_heads(v)  # [1, T, h, d]
            
            # 只对最后一个token计算attention（当前token）
            q_cur = q[:, -1:, :]  # [1, 1, h, d]
            k_all = k  # [1, T, h, d]
            v_all = v  # [1, T, h, d]
            
            # 计算attention scores
            attn_scores = torch.einsum("bthd,bThd->bhtT", q_cur, k_all) / (self.block.head_dim**0.5)
            # 应用causal mask: 当前token（位置T-1）应该能看到位置0到T-1的所有token
            # attn_scores形状: [1, h, 1, T]
            # 对于最后一个token，它应该能看到所有位置（包括自己），所以不需要mask
            # 但为了代码一致性和正确性，我们仍然应用causal mask
            T = k_all.shape[1]
            num_heads = q_cur.shape[2]
            # 创建causal mask: 下三角矩阵（包括对角线），这样最后一个token能看到所有位置
            # 实际上对于最后一个token，所有位置都是可见的，所以mask全为0
            causal_mask = torch.zeros((1, num_heads, 1, T), device=self.device)
            attn = F.softmax(attn_scores + causal_mask, dim=-1)
            ctx = torch.einsum("bhtT,bThd->bthd", attn, v_all)
            ctx = ctx.contiguous().view(1, 1, -1)
            attn_out = self.block.proj(ctx)
            
            # 只取最后一个token的hidden state
            hidden_cur = x[:, -1:, :] + attn_out
            hidden_cur = hidden_cur + self.block.ff(self.block.ln2(hidden_cur))
            hidden = hidden_cur
            
        else:
            # kv cache模式（paged或非paged）
            x = self.embed(
                torch.tensor([[token_id]], device=self.device, dtype=torch.long)
            )  # [1,1,hidden]

            past_k, past_v = cache.get_kv(req_id, layer=0)
            hidden, new_k, new_v = self.block(x, past_k, past_v)
            cache.append(req_id, layer=0, k=new_k, v=new_v)

        logits = self.head(self.ln_f(hidden))[:, -1, :]  # [1, vocab]
        next_token = int(torch.argmax(logits, dim=-1).item())
        return next_token

