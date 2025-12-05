# mini_vllm 执行流程详解

本文档详细说明一个 prompt 从进入系统到返回结果的完整执行流程。

## 📋 整体架构

```
用户请求 → FastAPI Server → Scheduler → Model → KV Cache → 返回结果
```

## 🔄 完整执行流程

### 阶段1: 请求接收与初始化

#### 1.1 HTTP 请求入口
**文件**: `mini_vllm/server.py`

```58:63:mini_vllm/server.py
@app.post("/generate")
async def generate(req: GenerateRequest) -> Dict:
    _ensure_runner()
    fut = scheduler.submit(req.prompt, req.max_new_tokens)
    result = await fut
    return result
```

**执行操作**:
- 接收 POST 请求，解析 `prompt` 和 `max_new_tokens`
- 调用 `_ensure_runner()` 确保调度器后台任务运行
- 调用 `scheduler.submit()` 提交请求
- 等待 Future 完成并返回结果

---

#### 1.2 确保调度器运行
**文件**: `mini_vllm/server.py`

```40:43:mini_vllm/server.py
def _ensure_runner() -> None:
    global _runner_task
    if _runner_task is None or _runner_task.done():
        _runner_task = asyncio.create_task(scheduler.run_forever())
```

**执行操作**:
- 检查调度器后台任务是否存在或已完成
- 如果不存在，创建新的异步任务运行 `scheduler.run_forever()`

---

### 阶段2: 请求提交与分词

#### 2.1 提交请求到调度器
**文件**: `mini_vllm/scheduler.py`

```75:83:mini_vllm/scheduler.py
def submit(self, prompt: str, max_new_tokens: int = 16) -> asyncio.Future:
    req_id = f"req-{next(_req_counter)}"
    prompt_tokens = self.tokenizer.encode(prompt)
    state = RequestState(
        req_id=req_id, prompt_tokens=prompt_tokens, max_new_tokens=max_new_tokens
    )
    self.cache.allocate_request(req_id)
    self.pending.append(state)
    return state.future
```

**执行操作**:
1. **生成请求ID**: `req_id = f"req-{next(_req_counter)}"` - 为每个请求分配唯一ID
2. **分词处理**: `prompt_tokens = self.tokenizer.encode(prompt)` - 将文本转换为token ID列表
3. **创建请求状态**: 创建 `RequestState` 对象，包含：
   - `req_id`: 请求ID
   - `prompt_tokens`: prompt的token列表
   - `max_new_tokens`: 最大生成token数
   - `generated`: 已生成的token列表（初始为空）
   - `position`: 当前位置（初始为0）
   - `future`: 异步Future对象，用于返回结果
4. **分配KV缓存**: `self.cache.allocate_request(req_id)` - 为请求分配KV缓存空间
5. **加入待处理队列**: `self.pending.append(state)` - 将请求加入pending队列
6. **返回Future**: 返回 `state.future`，调用者可以await等待结果

---

#### 2.2 Tokenizer 编码
**文件**: `mini_vllm/tokenizer.py`

```20:26:mini_vllm/tokenizer.py
def encode(self, text: str) -> List[int]:
    ids: List[int] = []
    for ch in text:
        code = ord(ch)
        if self.start_id <= code <= self.end_id:
            ids.append(self.offset + code - self.start_id)
    return ids if ids else [self.eos_id]
```

**执行操作**:
- 遍历文本的每个字符
- 将可打印ASCII字符（32-126）转换为token ID（2-96）
- 如果文本为空，返回EOS token（ID=1）
- 返回token ID列表

---

#### 2.3 分配KV缓存
**文件**: `mini_vllm/kv_cache.py`

```54:58:mini_vllm/kv_cache.py
def allocate_request(self, req_id: str) -> None:
    if req_id in self.caches:
        return
    layers = [LayerCache() for _ in range(self.num_layers)]
    self.caches[req_id] = layers
```

**执行操作**:
- 检查请求是否已存在缓存
- 为每个层创建 `LayerCache` 对象（本项目只有1层）
- 将层缓存列表存储到 `self.caches[req_id]`

---

### 阶段3: 调度器循环处理

#### 3.1 调度器主循环
**文件**: `mini_vllm/scheduler.py`

```85:97:mini_vllm/scheduler.py
async def run_forever(self, tick: float = 0.0) -> None:
    self.running = True
    try:
        while self.running:
            self._fill_active()
            if not self.active:
                await asyncio.sleep(0.01)
                continue
            self._decode_step()
            if tick > 0:
                await asyncio.sleep(tick)
    finally:
        self.running = False
```

**执行操作**:
- 持续循环直到 `self.running = False`
- 每次循环：
  1. 调用 `_fill_active()` 从pending队列填充active队列
  2. 如果active队列为空，休眠0.01秒后继续
  3. 调用 `_decode_step()` 执行一步解码
  4. 如果设置了tick，休眠指定时间

---

#### 3.2 填充活跃队列
**文件**: `mini_vllm/scheduler.py`

```102:105:mini_vllm/scheduler.py
def _fill_active(self) -> None:
    while self.pending and len(self.active) < self.max_batch_size:
        state = self.pending.popleft()
        self.active[state.req_id] = state
```

**执行操作**:
- 从 `pending` 队列取出请求
- 将请求添加到 `active` 字典（最多 `max_batch_size` 个）
- 实现连续批处理：新请求可以随时加入active批次

---

#### 3.3 解码步骤
**文件**: `mini_vllm/scheduler.py`

```107:135:mini_vllm/scheduler.py
def _decode_step(self) -> None:
    finished_ids: List[str] = []
    for state in list(self.active.values()):
        if state.finished:
            finished_ids.append(state.req_id)
            continue

        # 终止条件：生成满或遇到 EOS
        if len(state.generated) >= state.max_new_tokens:
            state.done(self.tokenizer)
            finished_ids.append(state.req_id)
            continue

        token_in = state.next_input()
        next_token = self.model.generate_token(
            token_id=token_in, req_id=state.req_id, cache=self.cache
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
```

**执行操作**:
对每个active请求：
1. **检查是否已完成**: 如果 `state.finished`，标记为完成
2. **检查生成数量**: 如果已生成 `max_new_tokens` 个token，调用 `state.done()` 完成请求
3. **获取输入token**: `token_in = state.next_input()` - 获取当前要处理的token
4. **模型生成**: 调用 `model.generate_token()` 生成下一个token
5. **记录token**: `state.record(next_token)` - 将生成的token记录到状态中
6. **检查EOS**: 如果生成EOS token，完成请求
7. **清理完成请求**: 释放KV缓存并从active队列移除

---

#### 3.4 获取下一个输入token
**文件**: `mini_vllm/scheduler.py`

```28:31:mini_vllm/scheduler.py
def next_input(self) -> int:
    if self.position < len(self.prompt_tokens):
        return self.prompt_tokens[self.position]
    return self.generated[-1]
```

**执行操作**:
- 如果还在处理prompt阶段（`position < len(prompt_tokens)`），返回prompt中的下一个token
- 如果prompt已处理完，返回最后一个生成的token（用于自回归生成）

---

#### 3.5 记录生成的token
**文件**: `mini_vllm/scheduler.py`

```33:36:mini_vllm/scheduler.py
def record(self, token_id: int) -> None:
    if self.position >= len(self.prompt_tokens):
        self.generated.append(token_id)
    self.position += 1
```

**执行操作**:
- 如果已处理完prompt（`position >= len(prompt_tokens)`），将token添加到 `generated` 列表
- 位置计数器 `position` 加1

---

### 阶段4: 模型前向推理

#### 4.1 模型生成token
**文件**: `mini_vllm/model.py`

```87:107:mini_vllm/model.py
@torch.inference_mode()
def generate_token(
    self,
    token_id: int,
    req_id: str,
    cache: KVCacheManager,
) -> int:
    """
    单 token 前向，使用并更新 KV cache。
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
```

**执行操作**:
1. **Token嵌入**: 将token ID转换为embedding向量 `[1, 1, hidden_size]`
2. **获取历史KV**: `cache.get_kv(req_id, layer=0)` - 获取该请求的历史K和V缓存
3. **Transformer前向**: `self.block(x, past_k, past_v)` - 执行注意力计算，返回：
   - `hidden`: 隐藏层输出
   - `new_k`: 当前token的K向量
   - `new_v`: 当前token的V向量
4. **更新KV缓存**: `cache.append()` - 将新的K和V追加到缓存中
5. **计算logits**: 通过最终层归一化和线性层得到词汇表logits
6. **选择token**: 使用argmax选择概率最高的token ID
7. **返回token**: 返回生成的token ID

---

#### 4.2 获取KV缓存
**文件**: `mini_vllm/kv_cache.py`

```93:108:mini_vllm/kv_cache.py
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
```

**执行操作**:
- 获取请求对应层的缓存
- 如果缓存为空，返回空的K和V张量
- 否则，将所有page中的K和V拼接成完整的张量
- 返回形状为 `[total_tokens, num_heads, head_dim]` 的K和V

---

#### 4.3 Transformer注意力块前向
**文件**: `mini_vllm/model.py`

```34:70:mini_vllm/model.py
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
```

**执行操作**:
1. **层归一化**: `self.ln1(x)` - 对输入进行归一化
2. **计算QKV**: `self.qkv(x_norm)` - 通过线性层计算Q、K、V
3. **分割多头**: `_split_heads()` - 将Q、K、V分割成多个头
4. **拼接历史KV**: 将历史K/V与当前K/V拼接
5. **计算注意力分数**: `einsum` 计算Q和K的点积，除以sqrt(head_dim)
6. **因果掩码**: 应用上三角掩码，确保只能看到之前的token
7. **Softmax**: 对注意力分数进行softmax归一化
8. **注意力输出**: 计算注意力加权后的V值
9. **残差连接**: `x + attn_out` - 添加残差连接
10. **前馈网络**: 通过FFN和第二个残差连接
11. **返回**: 返回隐藏层输出、新的K和V

---

#### 4.4 追加KV到缓存
**文件**: `mini_vllm/kv_cache.py`

```72:91:mini_vllm/kv_cache.py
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
```

**执行操作**:
- 获取请求对应层的缓存
- 如果当前page已满或不存在，创建新page
- 将K和V追加到当前page
- 如果K/V超过page容量，自动分配到新page
- 更新总token计数

---

### 阶段5: 请求完成与结果返回

#### 5.1 完成请求
**文件**: `mini_vllm/scheduler.py`

```38:49:mini_vllm/scheduler.py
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
```

**执行操作**:
1. **标记完成**: `self.finished = True`
2. **解码文本**: 使用tokenizer将token列表解码为文本
3. **设置结果**: 通过 `future.set_result()` 设置返回结果，包含：
   - `request_id`: 请求ID
   - `prompt`: 原始prompt文本
   - `output`: 完整输出文本（prompt + generated）
   - `generated_tokens`: 生成的token ID列表

---

#### 5.2 Tokenizer解码
**文件**: `mini_vllm/tokenizer.py`

```28:35:mini_vllm/tokenizer.py
def decode(self, ids: List[int]) -> str:
    chars = []
    for i in ids:
        if i == self.eos_id:
            break
        if self.offset <= i < self.vocab_size + self.offset:
            chars.append(chr(self.start_id + i - self.offset))
    return "".join(chars)
```

**执行操作**:
- 遍历token ID列表
- 遇到EOS token时停止
- 将token ID转换回ASCII字符
- 返回拼接的字符串

---

#### 5.3 释放KV缓存
**文件**: `mini_vllm/kv_cache.py`

```60:61:mini_vllm/kv_cache.py
def release_request(self, req_id: str) -> None:
    self.caches.pop(req_id, None)
```

**执行操作**:
- 从缓存字典中移除请求的KV缓存
- 释放内存资源

---

## 📊 流程图总结

```
用户发送POST请求
    ↓
[server.py] generate() 接收请求
    ↓
[server.py] _ensure_runner() 确保调度器运行
    ↓
[scheduler.py] submit() 提交请求
    ├─→ [tokenizer.py] encode() 分词
    ├─→ 创建 RequestState
    └─→ [kv_cache.py] allocate_request() 分配缓存
    ↓
请求加入 pending 队列
    ↓
[scheduler.py] run_forever() 主循环
    ↓
[scheduler.py] _fill_active() 填充活跃队列
    ↓
[scheduler.py] _decode_step() 解码步骤
    ├─→ [scheduler.py] next_input() 获取输入token
    ├─→ [model.py] generate_token() 生成token
    │   ├─→ Token嵌入
    │   ├─→ [kv_cache.py] get_kv() 获取历史KV
    │   ├─→ [model.py] block.forward() Transformer前向
    │   │   ├─→ 计算QKV
    │   │   ├─→ 注意力计算
    │   │   └─→ 前馈网络
    │   ├─→ [kv_cache.py] append() 更新KV缓存
    │   └─→ 返回生成的token
    ├─→ [scheduler.py] record() 记录token
    └─→ 检查终止条件
    ↓
[scheduler.py] done() 完成请求
    ├─→ [tokenizer.py] decode() 解码文本
    └─→ future.set_result() 设置结果
    ↓
[server.py] await fut 等待完成
    ↓
返回JSON结果给用户
```

## 🔑 关键设计点

1. **连续批处理**: 新请求可以随时加入active批次，无需等待批次完成
2. **KV Cache分页**: 使用page-based管理，按需分配和释放内存
3. **异步处理**: 使用asyncio实现非阻塞的请求处理
4. **自回归生成**: 每次只生成一个token，使用历史KV缓存加速

## 📝 数据流转

- **Prompt文本** → Token IDs → Embedding向量 → Transformer → Logits → Token ID → 文本
- **KV Cache**: 每次decode只计算当前token的K/V，历史K/V从缓存读取
- **请求状态**: RequestState跟踪prompt tokens、generated tokens、position等

