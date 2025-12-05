#!/usr/bin/env python3
"""
简单测试脚本：验证三种模式是否正常工作
"""

import asyncio
import mini_vllm.config as config
from mini_vllm.tokenizer import SimpleTokenizer
from mini_vllm.kv_cache import create_cache_manager
from mini_vllm.model import TinyTransformerLM
from mini_vllm.scheduler import Scheduler


async def test_mode(mode: str):
    """测试单个模式"""
    print(f"\n{'='*60}")
    print(f"Testing mode: {mode}")
    print(f"{'='*60}")
    
    config.ATTENTION_MODE = mode
    
    tokenizer = SimpleTokenizer()
    cache = create_cache_manager(
        num_layers=config.NUM_LAYERS,
        num_heads=config.NUM_HEADS,
        head_dim=config.HEAD_DIM,
        page_size=config.PAGE_SIZE,
        device=config.DEVICE,
    )
    model = TinyTransformerLM(device=config.DEVICE)
    scheduler = Scheduler(
        model=model,
        tokenizer=tokenizer,
        cache=cache,
        max_batch_size=config.MAX_BATCH_SIZE,
    )
    
    # 启动scheduler
    scheduler_task = asyncio.create_task(scheduler.run_forever())
    
    try:
        # 测试单个请求
        prompt = "Hello world"
        print(f"Prompt: '{prompt}'")
        print("Generating tokens...")
        
        future = scheduler.submit(prompt, max_new_tokens=10)
        result = await future
        
        print(f"Generated: {result['generated_tokens']}")
        print(f"Output: '{result['output']}'")
        print(f"✓ Mode {mode} works correctly!")
        
    except Exception as e:
        print(f"✗ Error in mode {mode}: {e}")
        import traceback
        traceback.print_exc()
    finally:
        scheduler.stop()
        scheduler_task.cancel()
        try:
            await scheduler_task
        except asyncio.CancelledError:
            pass


async def main():
    """测试所有三种模式"""
    modes = ["no_cache", "cache_no_paged", "cache_paged"]
    
    for mode in modes:
        await test_mode(mode)
        await asyncio.sleep(0.5)  # 短暂延迟
    
    print("\n" + "="*60)
    print("All modes tested!")
    print("="*60)


if __name__ == "__main__":
    asyncio.run(main())

