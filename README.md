## mini_vllm

一个使用 PyTorch/CUDA 实现的迷你版 vLLM Demo，包含：
- **三种 Attention 模式**：支持 no_cache、cache_no_paged、cache_paged 三种模式
- **KV Cache Paging**：按页管理 KV，decode 时按需分配、释放
- **Continuous Batching**：简单的多请求轮转调度，支持并发生成
- **Demo LLM Server**：基于 FastAPI 的简易推理接口
- **性能基准测试**：提供 benchmark 脚本对比三种模式的性能

### 目录结构
- `mini_vllm/tokenizer.py`：极简字符级分词器
- `mini_vllm/kv_cache.py`：三种 KV Cache 管理器（KVCacheManager、SimpleKVCacheManager、NoCacheManager）
- `mini_vllm/model.py`：小型单层 Transformer，支持三种 attention 模式
- `mini_vllm/scheduler.py`：连续批处理调度器，管理多请求并发
- `mini_vllm/server.py`：FastAPI Demo 服务
- `mini_vllm/config.py`：配置文件，包含 attention 模式等设置
- `benchmark.py`：性能基准测试脚本
- `benchmark_long.py`：长序列性能测试脚本
- `test_modes.py`：三种模式功能测试脚本
- `ATTENTION_MODES.md`：详细的 attention 模式说明文档

### Attention 模式

项目支持三种 attention 模式，可通过 `mini_vllm/config.py` 中的 `ATTENTION_MODE` 参数切换：

1. **no_cache**：不使用 KV cache，每次生成 token 时重新计算所有历史 token 的 attention
   - 优点：内存占用最小
   - 缺点：计算量最大，速度最慢

2. **cache_no_paged**：使用 KV cache 但不使用 paged attention，KV cache 连续存储
   - 优点：比 no_cache 快，实现简单
   - 缺点：内存分配不够灵活

3. **cache_paged**（默认）：使用 KV cache 和 paged attention，按 page 分配内存
   - 优点：内存使用高效，支持动态分配，性能最好
   - 缺点：实现复杂度较高

详细说明请参考 [ATTENTION_MODES.md](ATTENTION_MODES.md)

### 环境准备
```bash
conda activate mini_vllm  # 或其他 Python 3.10+ 环境
pip install -r requirements.txt
```

### 运行 Demo Server
```bash
uvicorn mini_vllm.server:app --host 0.0.0.0 --port 8000
```

### 调用示例
```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt":"hello","max_new_tokens":16}'
```

返回示例：
```json
{
  "request_id": "req-1",
  "prompt": "hello",
  "output": "hello ...generated text...",
  "generated_tokens": [ ...ids... ]
}
```

### 性能测试

运行 benchmark 脚本对比三种模式的性能：
```bash
python benchmark.py
```

运行长序列性能测试：
```bash
python benchmark_long.py
```

运行功能测试验证三种模式是否正常工作：
```bash
python test_modes.py
```

### 配置说明

主要配置参数在 `mini_vllm/config.py` 中：
- `ATTENTION_MODE`：attention 模式（"no_cache"、"cache_no_paged"、"cache_paged"）
- `PAGE_SIZE`：每个 KV Page 可容纳的 token 数（默认 128）
- `MAX_BATCH_SIZE`：最大批处理大小（默认 8）
- `DEVICE`：设备类型（"cuda" 或 "cpu"）

### 说明
- 模型极简、参数随机，仅用于展示 KV Paging + 连续批处理流程
- 如需替换为真实模型，可在 `model.py` 中接入 HuggingFace 模型并复用 KV Cache Manager 与调度器
- 三种 attention 模式可以方便地切换和对比，便于理解不同实现方式的性能差异

