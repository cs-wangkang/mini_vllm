#!/usr/bin/env python3
"""
Benchmark脚本：测试三种attention模式的性能
- no_cache: 非kv cache非paged attention
- cache_no_paged: kv cache非paged attention  
- cache_paged: kv cache + paged attention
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
        }

    async def run_benchmark(
        self,
        prompts: List[str],
        max_new_tokens: int = 32,
        num_runs: int = 5,
    ) -> Dict[str, float]:
        """运行benchmark并收集统计信息"""
        # 启动scheduler
        scheduler_task = asyncio.create_task(self.scheduler.run_forever())
        
        try:
            # 预热
            print("Warming up...")
            await self.run_single_request(prompts[0], max_new_tokens=10)
            await asyncio.sleep(0.5)
            
            # 运行多次测试
            print(f"\nRunning {num_runs} runs with {len(prompts)} prompts each...")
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
                    "requests": run_results,
                })
                
                print(f"Run {run + 1}/{num_runs}: {run_total_tokens} tokens in {run_total_time:.3f}s "
                      f"({run_throughput:.2f} tokens/s)")
            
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
    # 测试prompts
    test_prompts = [
        "Hello, how are you?",
        "The quick brown fox",
        "Python is a programming language",
        "Machine learning is fascinating",
        "Deep learning models",
    ]
    
    modes = ["no_cache", "cache_no_paged", "cache_paged"]
    results = []
    
    for mode in modes:
        try:
            benchmark = Benchmark(mode)
            stats = await benchmark.run_benchmark(
                prompts=test_prompts,
                max_new_tokens=32,
                num_runs=5,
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
    print("\n" + "="*80)
    print("BENCHMARK RESULTS SUMMARY")
    print("="*80)
    print(f"{'Mode':<20} {'Throughput (tok/s)':<25} {'Avg Latency (s)':<20}")
    print("-"*80)
    
    for stats in results:
        mode = stats["mode"]
        throughput = stats["avg_throughput"]
        latency = stats["avg_latency"]
        print(f"{mode:<20} {throughput:<25.2f} {latency:<20.3f}")
    
    print("\n" + "="*80)
    print("DETAILED STATISTICS")
    print("="*80)
    
    for stats in results:
        print(f"\nMode: {stats['mode']}")
        print(f"  Runs: {stats['num_runs']}")
        print(f"  Prompts per run: {stats['num_prompts']}")
        print(f"  Max new tokens: {stats['max_new_tokens']}")
        print(f"  Throughput: {stats['avg_throughput']:.2f} ± {stats['std_throughput']:.2f} tokens/s")
        print(f"    Range: [{stats['min_throughput']:.2f}, {stats['max_throughput']:.2f}]")
        print(f"  Latency: {stats['avg_latency']:.3f} ± {stats['std_latency']:.3f} s")
        print(f"    Range: [{stats['min_latency']:.3f}, {stats['max_latency']:.3f}]")


if __name__ == "__main__":
    asyncio.run(main())

