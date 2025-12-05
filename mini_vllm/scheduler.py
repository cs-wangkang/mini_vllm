from __future__ import annotations

import asyncio
import itertools
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional
from collections import deque

from .tokenizer import SimpleTokenizer
from .kv_cache import KVCacheManager, NoCacheManager, SimpleKVCacheManager, create_cache_manager
from .model import TinyTransformerLM
from . import config


_req_counter = itertools.count(1)


@dataclass
class RequestState:
    req_id: str
    prompt_tokens: List[int]
    max_new_tokens: int
    generated: List[int] = field(default_factory=list)
    position: int = 0  # 已消耗的 prompt + generated 数
    future: asyncio.Future = field(default_factory=asyncio.Future)
    finished: bool = False

    def next_input(self) -> int:
        if self.position < len(self.prompt_tokens):
            return self.prompt_tokens[self.position]
        if self.generated:
            return self.generated[-1]
        # 如果 generated 为空，说明还在处理 prompt，返回最后一个 prompt token
        return self.prompt_tokens[-1] if self.prompt_tokens else 0

    def record(self, token_id: int) -> None:
        if self.position >= len(self.prompt_tokens):
            self.generated.append(token_id)
        self.position += 1

    def done(self, tokenizer: SimpleTokenizer) -> None:
        self.finished = True
        if not self.future.done():
            text = tokenizer.decode(self.prompt_tokens + self.generated)
            self.future.set_result(
                {
                    "request_id": self.req_id,
                    "prompt": tokenizer.decode(self.prompt_tokens),
                    "output": text,
                    "generated_tokens": self.generated,
                }
            )


class Scheduler:
    """
    简易连续批处理调度器：
    - pending 队列接收新请求
    - active 队列轮询执行，每次取 max_batch_size
    - 每个 step 对 batch 内请求各 decode 1 token
    """

    def __init__(
        self,
        model: TinyTransformerLM,
        tokenizer: SimpleTokenizer,
        cache: KVCacheManager | SimpleKVCacheManager | NoCacheManager,
        max_batch_size: int = config.MAX_BATCH_SIZE,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.cache = cache
        self.max_batch_size = max_batch_size
        self.pending: Deque[RequestState] = deque()
        self.active: Dict[str, RequestState] = {}
        self.running = False

    def submit(self, prompt: str, max_new_tokens: int = 16) -> asyncio.Future:
        req_id = f"req-{next(_req_counter)}"
        prompt_tokens = self.tokenizer.encode(prompt)
        state = RequestState(
            req_id=req_id, prompt_tokens=prompt_tokens, max_new_tokens=max_new_tokens
        )
        self.cache.allocate_request(req_id)
        self.pending.append(state)
        return state.future

    async def run_forever(self, tick: float = 0.0) -> None:
        self.running = True
        try:
            while self.running:
                self._fill_active()
                if not self.active:
                    await asyncio.sleep(0.01)
                    continue
                print(f"[scheduler] active={len(self.active)} pending={len(self.pending)}")
                await self._decode_step()
                await asyncio.sleep(tick if tick > 0 else 0)
        finally:
            self.running = False

    def stop(self) -> None:
        self.running = False

    def _fill_active(self) -> None:
        while self.pending and len(self.active) < self.max_batch_size:
            state = self.pending.popleft()
            self.active[state.req_id] = state

    async def _decode_step(self) -> None:
        """异步执行 decode step，避免阻塞事件循环"""
        finished_ids: List[str] = []
        for state in list[RequestState](self.active.values()):
            if state.finished:
                finished_ids.append(state.req_id)
                continue

            # 终止条件：生成满或遇到 EOS
            if len(state.generated) >= state.max_new_tokens:
                state.done(self.tokenizer)
                finished_ids.append(state.req_id)
                continue

            token_in = state.next_input()
            # 将同步的模型推理放到线程池中执行，避免阻塞事件循环
            # 对于no_cache模式，需要传递token历史（不包括当前token_in）
            token_history = None
            if isinstance(self.cache, NoCacheManager):
                # token_history应该包含已处理的token（position之前的token）
                # 因为generate_token会将token_in添加到token_history中
                token_history = state.prompt_tokens[:state.position] + state.generated
            
            next_token = await asyncio.to_thread(
                self.model.generate_token,
                token_id=token_in,
                req_id=state.req_id,
                cache=self.cache,
                token_history=token_history,
            )
            state.record(next_token)

            if next_token == self.tokenizer.eos_id:
                state.done(self.tokenizer)
                finished_ids.append(state.req_id)

        for rid in finished_ids:
            self.cache.release_request(rid)
            state = self.active.pop(rid, None)
            if state and not state.future.done():
                state.done(self.tokenizer)

