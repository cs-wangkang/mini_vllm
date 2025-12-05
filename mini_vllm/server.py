import asyncio
from typing import Dict

from fastapi import FastAPI
from pydantic import BaseModel

from .tokenizer import SimpleTokenizer
from .kv_cache import create_cache_manager
from .model import TinyTransformerLM
from .scheduler import Scheduler
from . import config


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 16


app = FastAPI(title="mini_vllm")

# 全局组件
tokenizer = SimpleTokenizer()
cache = create_cache_manager(
    num_layers=config.NUM_LAYERS,
    num_heads=config.NUM_HEADS,
    head_dim=config.HEAD_DIM,
    page_size=config.PAGE_SIZE,
    device=config.DEVICE,
)
print(f"[server] Using attention mode: {config.ATTENTION_MODE}")
model = TinyTransformerLM(device=config.DEVICE)
scheduler = Scheduler(
    model=model,
    tokenizer=tokenizer,
    cache=cache,
    max_batch_size=config.MAX_BATCH_SIZE,
)
_runner_task: asyncio.Task | None = None


def _ensure_runner() -> None:
    global _runner_task
    if _runner_task is None or _runner_task.done():
        _runner_task = asyncio.create_task(scheduler.run_forever())


@app.on_event("startup")
async def _start_worker() -> None:
    _ensure_runner()


@app.on_event("shutdown")
async def _shutdown() -> None:
    scheduler.stop()
    if _runner_task:
        await asyncio.sleep(0.01)


@app.post("/generate")
async def generate(req: GenerateRequest) -> Dict:
    _ensure_runner()
    print(f"[api] submit req prompt='{req.prompt}' max_new_tokens={req.max_new_tokens}")
    fut = scheduler.submit(req.prompt, req.max_new_tokens)
    result = await fut
    print(f"[api] done req_id={result['request_id']}")
    return result

