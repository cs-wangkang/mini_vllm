## mini_vllm

一个使用 PyTorch/CUDA 实现的迷你版 vLLM Demo，包含：
- **KV Cache Paging**：按页管理 KV，decode 时按需分配、释放。
- **Continuous Batching**：简单的多请求轮转调度，支持并发生成。
- **Demo LLM Server**：基于 FastAPI 的简易推理接口。

### 目录结构
- `mini_vllm/tokenizer.py`：极简字符级分词器。
- `mini_vllm/kv_cache.py`：KV Page 与 Cache 管理。
- `mini_vllm/model.py`：小型单层 Transformer，支持 KV 缓存。
- `mini_vllm/scheduler.py`：连续批处理调度器，管理多请求并发。
- `mini_vllm/server.py`：FastAPI Demo 服务。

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

### 说明
- 模型极简、参数随机，仅用于展示 KV Paging + 连续批处理流程。
- KV Page 大小、批大小等可在 `mini_vllm/config.py` 调整。
- 如需替换为真实模型，可在 `model.py` 中接入 HuggingFace 模型并复用 KV Cache Manager 与调度器。

