from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import torch


@dataclass
class KVPage:
    key: torch.Tensor
    value: torch.Tensor
    capacity: int
    size: int = 0

    def remaining(self) -> int:
        return self.capacity - self.size

    def append(self, k: torch.Tensor, v: torch.Tensor) -> None:
        tokens = k.shape[0]
        self.key[self.size : self.size + tokens].copy_(k)
        self.value[self.size : self.size + tokens].copy_(v)
        self.size += tokens


@dataclass
class LayerCache:
    pages: List[KVPage] = field(default_factory=list)
    total_tokens: int = 0


class KVCacheManager:
    """
    Page-based KV Cache 管理器：
    - 按 request + layer 维护 KVPage 列表。
    - 每次 decode 追加到当前 page，不够则分配新 page。
    """

    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        page_size: int,
        device: str = "cuda",
    ):
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.page_size = page_size
        self.device = device
        self.caches: Dict[str, List[LayerCache]] = {}

    def allocate_request(self, req_id: str) -> None:
        if req_id in self.caches:
            return
        layers = [LayerCache() for _ in range(self.num_layers)]
        self.caches[req_id] = layers

    def release_request(self, req_id: str) -> None:
        self.caches.pop(req_id, None)

    def _new_page(self) -> KVPage:
        key = torch.zeros(
            (self.page_size, self.num_heads, self.head_dim),
            device=self.device,
            dtype=torch.float16,
        )
        value = torch.zeros_like(key)
        return KVPage(key=key, value=value, capacity=self.page_size)

    def append(
        self, req_id: str, layer: int, k: torch.Tensor, v: torch.Tensor
    ) -> None:
        """
        k/v shape: [tokens, num_heads, head_dim]
        """
        layers = self.caches[req_id]
        layer_cache = layers[layer]

        remaining = k
        remaining_v = v
        while remaining.shape[0] > 0:
            if not layer_cache.pages or layer_cache.pages[-1].remaining() == 0:
                layer_cache.pages.append(self._new_page())
            page = layer_cache.pages[-1]
            take = min(page.remaining(), remaining.shape[0])
            page.append(remaining[:take], remaining_v[:take])
            remaining = remaining[take:]
            remaining_v = remaining_v[take:]
            layer_cache.total_tokens += take

    def get_kv(self, req_id: str, layer: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        返回已拼接的 K/V，形状 [total_tokens, num_heads, head_dim]
        """
        layers = self.caches.get(req_id)
        if layers is None:
            raise KeyError(f"unknown request {req_id}")
        layer_cache = layers[layer]
        if not layer_cache.pages:
            return (
                torch.zeros((0, self.num_heads, self.head_dim), device=self.device),
                torch.zeros((0, self.num_heads, self.head_dim), device=self.device),
            )
        keys = [p.key[: p.size] for p in layer_cache.pages if p.size > 0]
        values = [p.value[: p.size] for p in layer_cache.pages if p.size > 0]
        return torch.cat(keys, dim=0), torch.cat(values, dim=0)

    def total_tokens(self, req_id: str) -> int:
        if req_id not in self.caches:
            return 0
        return sum(layer.total_tokens for layer in self.caches[req_id])

