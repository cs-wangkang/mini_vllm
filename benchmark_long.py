#!/usr/bin/env python3
"""
Benchmark脚本：测试长序列场景下三种attention模式的性能
在长序列场景下，KV cache的优势应该更明显
"""

import asyncio
import time
import statistics
from typing import List, Dict
import sys

# 修改config以切换模式
import mini_vllm.config as config
from mini_vllm.tokenizer import SimpleTokenizer
from mini_vllm.kv_cache import create_cache_manager
from mini_vllm.model import TinyTransformerLM
from mini_vllm.scheduler import Scheduler


class Benchmark:
    def __init__(self, mode: str):
        """初始化benchmark，设置attention模式"""
        config.ATTENTION_MODE = mode
        print(f"\n{'='*60}")
        print(f"Benchmark Mode: {mode}")
        print(f"{'='*60}")
        
        self.tokenizer = SimpleTokenizer()
        self.cache = create_cache_manager(
            num_layers=config.NUM_LAYERS,
            num_heads=config.NUM_HEADS,
            head_dim=config.HEAD_DIM,
            page_size=config.PAGE_SIZE,
            device=config.DEVICE,
        )
        self.model = TinyTransformerLM(device=config.DEVICE)
        self.scheduler = Scheduler(
            model=self.model,
            tokenizer=self.tokenizer,
            cache=self.cache,
            max_batch_size=config.MAX_BATCH_SIZE,
        )
        self.mode = mode

    async def run_single_request(
        self, prompt: str, max_new_tokens: int
    ) -> Dict[str, float]:
        """运行单个请求并测量时间"""
        start_time = time.time()
        future = self.scheduler.submit(prompt, max_new_tokens)
        result = await future
        end_time = time.time()
        
        elapsed = end_time - start_time
        num_tokens = len(result["generated_tokens"])
        tokens_per_sec = num_tokens / elapsed if elapsed > 0 else 0
        
        return {
            "elapsed_time": elapsed,
            "num_tokens": num_tokens,
            "tokens_per_sec": tokens_per_sec,
            "prompt_length": len(self.tokenizer.encode(prompt)),
            "total_length": len(self.tokenizer.encode(prompt)) + num_tokens,
        }

    async def run_benchmark(
        self,
        prompts: List[str],
        max_new_tokens: int = 128,
        num_runs: int = 3,
    ) -> Dict[str, float]:
        """运行benchmark并收集统计信息"""
        # 启动scheduler
        scheduler_task = asyncio.create_task(self.scheduler.run_forever())
        
        try:
            # 预热
            print("Warming up...")
            await self.run_single_request(prompts[0], max_new_tokens=20)
            await asyncio.sleep(0.5)
            
            # 运行多次测试
            print(f"\nRunning {num_runs} runs with {len(prompts)} prompts each...")
            print(f"Max new tokens: {max_new_tokens}")
            all_results = []
            
            for run in range(num_runs):
                run_start = time.time()
                run_results = []
                
                for prompt in prompts:
                    result = await self.run_single_request(prompt, max_new_tokens)
                    run_results.append(result)
                    await asyncio.sleep(0.01)  # 小延迟避免过载
                
                run_end = time.time()
                run_total_time = run_end - run_start
                run_total_tokens = sum(r["num_tokens"] for r in run_results)
                run_throughput = run_total_tokens / run_total_time if run_total_time > 0 else 0
                
                all_results.append({
                    "run": run + 1,
                    "total_time": run_total_time,
                    "total_tokens": run_total_tokens,
                    "throughput": run_throughput,
                    "avg_latency": statistics.mean([r["elapsed_time"] for r in run_results]),
                    "avg_total_length": statistics.mean([r["total_length"] for r in run_results]),
                    "requests": run_results,
                })
                
                print(f"Run {run + 1}/{num_runs}: {run_total_tokens} tokens in {run_total_time:.3f}s "
                      f"({run_throughput:.2f} tokens/s, avg seq length: {all_results[-1]['avg_total_length']:.1f})")
            
            # 计算统计信息
            throughputs = [r["throughput"] for r in all_results]
            latencies = [r["avg_latency"] for r in all_results]
            
            stats = {
                "mode": self.mode,
                "num_runs": num_runs,
                "num_prompts": len(prompts),
                "max_new_tokens": max_new_tokens,
                "avg_throughput": statistics.mean(throughputs),
                "std_throughput": statistics.stdev(throughputs) if len(throughputs) > 1 else 0,
                "min_throughput": min(throughputs),
                "max_throughput": max(throughputs),
                "avg_latency": statistics.mean(latencies),
                "std_latency": statistics.stdev(latencies) if len(latencies) > 1 else 0,
                "min_latency": min(latencies),
                "max_latency": max(latencies),
                "avg_seq_length": statistics.mean([r["avg_total_length"] for r in all_results]),
            }
            
            return stats
            
        finally:
            self.scheduler.stop()
            scheduler_task.cancel()
            try:
                await scheduler_task
            except asyncio.CancelledError:
                pass


async def main():
    """主函数：运行所有三种模式的benchmark"""
    # 使用较长的prompts和更多的生成token来测试
    test_prompts = [
        "The quick brown fox jumps over the lazy dog. " * 5,  # 长prompt
        "Python is a powerful programming language used for machine learning. " * 3,
        "Deep learning models require large amounts of data and computational resources. " * 3,
    ]
    
    # 测试不同的序列长度
    test_configs = [
        {"max_new_tokens": 64, "name": "Medium (64 tokens)"},
        {"max_new_tokens": 128, "name": "Long (128 tokens)"},
        {"max_new_tokens": 256, "name": "Very Long (256 tokens)"},
    ]
    
    modes = ["no_cache", "cache_no_paged", "cache_paged"]
    
    for config_item in test_configs:
        max_new_tokens = config_item["max_new_tokens"]
        print(f"\n{'#'*80}")
        print(f"Testing with {config_item['name']} (max_new_tokens={max_new_tokens})")
        print(f"{'#'*80}")
        
        results = []
        
        for mode in modes:
            try:
                benchmark = Benchmark(mode)
                stats = await benchmark.run_benchmark(
                    prompts=test_prompts,
                    max_new_tokens=max_new_tokens,
                    num_runs=3,
                )
                results.append(stats)
                
                # 清理
                del benchmark
                await asyncio.sleep(1)  # 给GPU一些时间清理
                
            except Exception as e:
                print(f"Error running benchmark for {mode}: {e}")
                import traceback
                traceback.print_exc()
        
        # 打印对比结果
        print(f"\n{'='*80}")
        print(f"RESULTS FOR {config_item['name'].upper()}")
        print(f"{'='*80}")
        print(f"{'Mode':<20} {'Throughput':<20} {'Latency (s)':<20} {'Avg Seq Len':<15}")
        print("-"*80)
        
        for stats in results:
            mode = stats["mode"]
            throughput = stats["avg_throughput"]
            latency = stats["avg_latency"]
            seq_len = stats["avg_seq_length"]
            print(f"{mode:<20} {throughput:<20.2f} {latency:<20.3f} {seq_len:<15.1f}")
        
        print("\n" + "="*80)


if __name__ == "__main__":
    asyncio.run(main())

