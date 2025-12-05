from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import torch
from . import config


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
    # 缓存拼接后的KV，避免重复拼接
    _cached_k: torch.Tensor | None = field(default=None)
    _cached_v: torch.Tensor | None = field(default=None)
    _cached_size: int = 0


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
        
        # 清除缓存，因为KV已更新
        layer_cache._cached_k = None
        layer_cache._cached_v = None
        layer_cache._cached_size = 0

    def get_kv(self, req_id: str, layer: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        返回已拼接的 K/V，形状 [total_tokens, num_heads, head_dim]
        优化：使用缓存避免重复拼接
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
        
        # 检查缓存是否有效
        if (layer_cache._cached_k is not None and 
            layer_cache._cached_v is not None and
            layer_cache._cached_size == layer_cache.total_tokens):
            return layer_cache._cached_k, layer_cache._cached_v
        
        # 需要重新拼接
        non_empty_pages = [p for p in layer_cache.pages if p.size > 0]
        
        # 优化：如果只有一个非空page，直接返回而不拼接
        if len(non_empty_pages) == 1:
            page = non_empty_pages[0]
            k, v = page.key[:page.size], page.value[:page.size]
        else:
            # 多个pages时需要拼接
            keys = [p.key[: p.size] for p in non_empty_pages]
            values = [p.value[: p.size] for p in non_empty_pages]
            k = torch.cat(keys, dim=0)
            v = torch.cat(values, dim=0)
        
        # 更新缓存
        layer_cache._cached_k = k
        layer_cache._cached_v = v
        layer_cache._cached_size = layer_cache.total_tokens
        
        return k, v

    def total_tokens(self, req_id: str) -> int:
        if req_id not in self.caches:
            return 0
        return sum(layer.total_tokens for layer in self.caches[req_id])


class SimpleKVCacheManager:
    """
    简单的非paged KV Cache管理器：
    - 按 request + layer 维护连续的K/V张量
    - 使用预分配+动态扩展策略，避免频繁cat操作
    """

    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        device: str = "cuda",
        initial_capacity: int = 256,
    ):
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.device = device
        self.initial_capacity = initial_capacity
        # 存储 (k_tensor, v_tensor, current_size) 元组
        self.caches: Dict[str, List[Tuple[torch.Tensor, torch.Tensor, int]]] = {}

    def allocate_request(self, req_id: str) -> None:
        if req_id in self.caches:
            return
        # 每层预分配初始容量
        layers = []
        for _ in range(self.num_layers):
            k = torch.zeros(
                (self.initial_capacity, self.num_heads, self.head_dim),
                device=self.device,
                dtype=torch.float16,
            )
            v = torch.zeros_like(k)
            layers.append((k, v, 0))  # (k_tensor, v_tensor, current_size)
        self.caches[req_id] = layers

    def release_request(self, req_id: str) -> None:
        self.caches.pop(req_id, None)

    def _ensure_capacity(self, tensor: torch.Tensor, current_size: int, needed_size: int) -> torch.Tensor:
        """如果容量不够，扩展张量"""
        if needed_size <= tensor.shape[0]:
            return tensor
        # 扩展容量：分配新的大小为原来的2倍或至少满足需求
        new_capacity = max(needed_size, tensor.shape[0] * 2)
        new_tensor = torch.zeros(
            (new_capacity, tensor.shape[1], tensor.shape[2]),
            device=tensor.device,
            dtype=tensor.dtype,
        )
        new_tensor[:current_size] = tensor[:current_size]
        return new_tensor

    def append(
        self, req_id: str, layer: int, k: torch.Tensor, v: torch.Tensor
    ) -> None:
        """
        k/v shape: [tokens, num_heads, head_dim]
        """
        layers = self.caches[req_id]
        old_k, old_v, current_size = layers[layer]
        new_tokens = k.shape[0]
        new_size = current_size + new_tokens
        
        # 确保容量足够
        old_k = self._ensure_capacity(old_k, current_size, new_size)
        old_v = self._ensure_capacity(old_v, current_size, new_size)
        
        # 直接写入，避免cat操作
        old_k[current_size:new_size] = k
        old_v[current_size:new_size] = v
        
        layers[layer] = (old_k, old_v, new_size)

    def get_kv(self, req_id: str, layer: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        返回已拼接的 K/V，形状 [total_tokens, num_heads, head_dim]
        """
        layers = self.caches.get(req_id)
        if layers is None:
            raise KeyError(f"unknown request {req_id}")
        k, v, current_size = layers[layer]
        # 只返回实际使用的部分
        return k[:current_size], v[:current_size]

    def total_tokens(self, req_id: str) -> int:
        if req_id not in self.caches:
            return 0
        # 返回第一层的token数（所有层应该相同）
        if self.caches[req_id]:
            _, _, size = self.caches[req_id][0]
            return size
        return 0


class NoCacheManager:
    """
    不使用KV Cache的管理器（占位符，实际不使用cache）
    """

    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        device: str = "cuda",
    ):
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.device = device
        # 存储所有历史token用于重新计算
        self.token_history: Dict[str, List[int]] = {}

    def allocate_request(self, req_id: str) -> None:
        if req_id not in self.token_history:
            self.token_history[req_id] = []

    def release_request(self, req_id: str) -> None:
        self.token_history.pop(req_id, None)

    def append_token(self, req_id: str, token_id: int) -> None:
        """记录token历史"""
        if req_id not in self.token_history:
            self.token_history[req_id] = []
        self.token_history[req_id].append(token_id)

    def get_token_history(self, req_id: str) -> List[int]:
        """获取所有历史token"""
        return self.token_history.get(req_id, [])

    def append(self, req_id: str, layer: int, k: torch.Tensor, v: torch.Tensor) -> None:
        """占位方法，实际不使用"""
        pass

    def get_kv(self, req_id: str, layer: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """返回空的K/V"""
        return (
            torch.zeros((0, self.num_heads, self.head_dim), device=self.device),
            torch.zeros((0, self.num_heads, self.head_dim), device=self.device),
        )

    def total_tokens(self, req_id: str) -> int:
        return len(self.token_history.get(req_id, []))


def create_cache_manager(
    num_layers: int,
    num_heads: int,
    head_dim: int,
    page_size: int = 128,
    device: str = "cuda",
) -> KVCacheManager | SimpleKVCacheManager | NoCacheManager:
    """根据配置创建对应的cache管理器"""
    mode = config.ATTENTION_MODE
    if mode == "no_cache":
        return NoCacheManager(num_layers, num_heads, head_dim, device)
    elif mode == "cache_no_paged":
        return SimpleKVCacheManager(num_layers, num_heads, head_dim, device)
    elif mode == "cache_paged":
        return KVCacheManager(num_layers, num_heads, head_dim, page_size, device)
    else:
        raise ValueError(f"Unknown attention mode: {mode}")

