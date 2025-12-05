# Attention模式说明

本项目支持三种attention模式，可以通过配置参数进行切换。

## 三种模式

### 1. no_cache - 非KV Cache非Paged Attention
- **特点**: 不使用KV cache，每次生成token时都重新计算所有历史token的attention
- **优点**: 内存占用最小（不存储KV cache）
- **缺点**: 计算量最大，速度最慢
- **适用场景**: 内存受限或需要验证正确性的场景

### 2. cache_no_paged - KV Cache非Paged Attention
- **特点**: 使用KV cache但不使用paged attention，KV cache连续存储
- **优点**: 比no_cache快，实现简单
- **缺点**: 内存分配不够灵活，可能产生碎片
- **适用场景**: 中等长度的序列生成

### 3. cache_paged - KV Cache + Paged Attention（默认）
- **特点**: 使用KV cache和paged attention，按page分配内存
- **优点**: 内存使用高效，支持动态分配，性能最好
- **缺点**: 实现复杂度较高
- **适用场景**: 生产环境，长序列生成，批处理

## 使用方法

### 方法1: 修改配置文件

编辑 `mini_vllm/config.py`:

```python
ATTENTION_MODE = "cache_paged"  # 可选: "no_cache", "cache_no_paged", "cache_paged"
```

### 方法2: 在代码中动态修改

```python
import mini_vllm.config as config

config.ATTENTION_MODE = "no_cache"  # 切换到非cache模式
```

## Benchmark

运行benchmark脚本比较三种模式的性能:

```bash
python benchmark.py
```

benchmark会：
1. 依次测试三种模式
2. 测量吞吐量（tokens/秒）和延迟
3. 输出对比结果和详细统计信息

## 测试

运行测试脚本验证三种模式是否正常工作:

```bash
python test_modes.py
```

## 性能对比预期

一般来说，性能排序为：
1. **cache_paged** - 最快，内存效率最高
2. **cache_no_paged** - 中等速度
3. **no_cache** - 最慢，但内存占用最小

具体性能差异取决于：
- 序列长度（越长，no_cache越慢）
- 硬件配置（GPU/CPU）
- 批处理大小

